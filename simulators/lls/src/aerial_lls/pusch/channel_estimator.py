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

"""GPU-native PUSCH channel estimator derived from LLS."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import torch
from numpy.typing import NDArray

from .config import PuschCaseConfig
from .dft_channel_estimator import PuschDftEstimator
from .rkhs import PuschRkhsEstimator


@dataclass(frozen=True, slots=True)
class PuschChannelEstimate:
    estimate: torch.Tensor
    ls_estimate: torch.Tensor
    r0: torch.Tensor
    r1: torch.Tensor
    delay_mean: torch.Tensor
    delay_mean_microseconds: torch.Tensor
    delay_spread_microseconds: torch.Tensor
    shift_sequence: torch.Tensor
    shift_sequence4: torch.Tensor
    unshift_sequence: torch.Tensor
    unshift_sequence4: torch.Tensor


def _sinc(values: NDArray[np.float64]) -> NDArray[np.float64]:
    result = np.ones(values.shape, dtype=np.float64)
    nonzero = values != 0
    result[nonzero] = np.sin(np.pi * values[nonzero]) / (np.pi * values[nonzero])
    return result


def _legacy_filter(
    data_start: int,
    output_subcarriers: int,
    dmrs_subcarriers: int,
    dmrs_start: int,
    noise: float,
    spacing: float,
    delay_spread: float,
) -> NDArray[np.float64]:
    """Pinned LLS _derive_legacy_filter operation order."""

    frequency = spacing * np.arange(
        data_start, data_start + output_subcarriers + 1, dtype=np.float64
    )
    dmrs_frequency = spacing * (
        2 * np.arange(dmrs_start, dmrs_start + dmrs_subcarriers, dtype=np.float64) + 1
    )
    frequency_occ = np.ones((dmrs_subcarriers, 1), dtype=np.float64)
    frequency_occ[1::2, 0] = -1
    first, second = np.meshgrid(dmrs_frequency, dmrs_frequency)
    received_covariance = _sinc(delay_spread * (first - second))
    received_covariance = (
        frequency_occ @ frequency_occ.T + np.ones((dmrs_subcarriers, dmrs_subcarriers))
    ) * received_covariance
    received_covariance = 2 * received_covariance
    received_covariance = received_covariance + noise * np.eye(dmrs_subcarriers)
    first, second = np.meshgrid(dmrs_frequency, frequency)
    cross_covariance = math.sqrt(2) * _sinc(delay_spread * (first - second))
    return cross_covariance @ np.linalg.pinv(received_covariance)


def _legacy_filter_bank(
    spacing: float, delay_spread: float
) -> dict[str, NDArray[np.float64]]:
    """Build every host filter matrix before conversion to device weights."""
    # Name, first output subcarrier, output subcarriers, DMRS subcarriers.
    filter_windows = (
        ("lower", 0, 24, 24),
        ("middle", 12, 24, 24),
        ("upper", 24, 24, 24),
        ("standard_lower", 0, 48, 48),
        ("standard_middle", 24, 48, 48),
        ("standard_upper", 48, 48, 48),
        ("one_prb", 0, 12, 6),
        ("two_prb", 0, 24, 12),
        ("three_prb", 0, 36, 18),
    )
    # Finish all host matrices before allocating device weights.
    matrices = {}
    for name, data_start, output_subcarriers, dmrs_subcarriers in filter_windows:
        matrices[name] = _legacy_filter(
            data_start=data_start,
            output_subcarriers=output_subcarriers,
            dmrs_subcarriers=dmrs_subcarriers,
            dmrs_start=0,
            noise=0.001,
            spacing=spacing,
            delay_spread=delay_spread,
        )
    return matrices


class PuschChannelEstimator:
    """Prepared PUSCH estimator for one DMRS position."""

    def __init__(
        self,
        config: PuschCaseConfig,
        *,
        device: torch.device | str,
        complex_dtype: torch.dtype = torch.complex128,
        fast: bool = False,
        ext_estimate_func: Callable[..., torch.Tensor | None] | None = None,
    ) -> None:
        """Configure one DMRS position's built-in or external estimator.

        Args:
            config: Resolved case scoped to exactly one DMRS position.
            device: Device on which estimation runs.
            complex_dtype: Complex64 or complex128 working precision.
            fast: Enable the existing fast numerical path.
            ext_estimate_func: Optional ``estimate(ls_pilots, *, config)``
                callback overriding the built-in selector. Receives read-only
                complex pilots [6 * n_prb, n_layers, n_rx] after DMRS
                descrambling and OCC combination, and this position's config.
                Returns a finite, physical-scale channel tensor
                [n_rx, n_layers, n_subcarriers] with matching dtype/device
                and zeros outside the allocation. Return None to use the
                configured built-in estimator for this position. Custom
                tensors require type-1,
                maxLength-1 DMRS without transform precoding or per-PRG
                estimation. None uses the configured built-in estimator.
        """
        if len(config.dmrs.symbols) != config.dmrs.max_length:
            raise ValueError("one prepared estimator owns exactly one DMRS position")
        self.config = config
        self.device = torch.device(device)
        if complex_dtype not in (torch.complex64, torch.complex128):
            raise ValueError("channel estimator dtype must be complex64 or complex128")
        self.complex_dtype = complex_dtype
        self.fast = bool(fast)
        self._single_mmse_temporaries = (
            config.receiver.channel_estimator == 1
            and getattr(config.channel, "channel_type", None) == "P2P"
        )
        self.real_dtype = (
            torch.float32 if complex_dtype == torch.complex64 else torch.float64
        )
        if ext_estimate_func is not None and not callable(ext_estimate_func):
            raise TypeError("custom channel estimator must be callable")
        self._builtin_estimator: PuschChannelEstimator | None = None
        self._ext_estimate_func = ext_estimate_func
        if ext_estimate_func is not None:
            self.dft = None
            self.rkhs = None
            self._prg_estimators = ()
            self.symbol_indices = (
                torch.as_tensor(
                    config.dmrs.symbols, dtype=torch.int64, device=self.device
                )
                - 1
            )
            return
        self.dft = (
            PuschDftEstimator(config, self.device)
            if config.receiver.channel_estimator == 4
            else None
        )
        self.symbol_indices = (
            torch.as_tensor(config.dmrs.symbols, dtype=torch.int64, device=self.device)
            - 1
        )
        self.delay_spread_levels = (
            torch.as_tensor(
                (7.22e-8, 1.443e-7, 2.887e-7, 5.774e-7),
                dtype=self.real_dtype,
                device=self.device,
            )
            * 1e6
        )
        self._prg_counts: tuple[int, ...] = ()
        self._prg_estimators: tuple[PuschChannelEstimator, ...] = ()
        if (
            config.per_prg_channel_estimation_enabled
            and config.receiver.channel_estimator != 4
        ):
            if config.prg_size > 4:
                raise NotImplementedError(
                    "per-PRG channel estimation supports PRG size <= 4"
                )
            full_prgs, remainder = divmod(config.allocation.rb_size, config.prg_size)
            self._prg_counts = (config.prg_size,) * full_prgs + (
                (remainder,) if remainder else ()
            )
            estimators = []
            prb_offset = 0
            for prb_count in self._prg_counts:
                allocation = replace(
                    config.allocation,
                    rb_start=config.allocation.rb_start + prb_offset,
                    rb_size=prb_count,
                    start_prb_one_based=(
                        config.allocation.start_prb_one_based + prb_offset
                    ),
                )
                estimators.append(
                    PuschChannelEstimator(
                        replace(
                            config,
                            allocation=allocation,
                            per_prg_channel_estimation_enabled=False,
                            num_prgs=1,
                            prg_size=prb_count,
                        ),
                        device=self.device,
                        complex_dtype=self.complex_dtype,
                        fast=self.fast,
                    )
                )
                prb_offset += prb_count
            self._prg_estimators = tuple(estimators)
        self.rkhs = (
            PuschRkhsEstimator(
                config, device=self.device, complex_dtype=self.complex_dtype
            )
            if config.receiver.channel_estimator == 2
            else None
        )
        if self.dft is not None:
            return
        spacing = 15e3 * 2**config.carrier.numerology
        # Selector-1 uses SimCtrl.delaySpread as its fixed MMSE window when
        # dynamic W updates are disabled. LLS overrides this for TC7376.
        window = config.receiver.delay_spread_seconds
        matrices = _legacy_filter_bank(spacing, window)
        self.weights = {}
        for name, matrix in matrices.items():
            self.weights[name] = torch.as_tensor(
                matrix, dtype=self.complex_dtype, device=self.device
            )
        # initgNB builds the selector-0 LS/MMSE phase tables from the default
        # one-microsecond delay spread and projects them through fp16nv before
        # detection.  Keep this legacy table distinct from selector 1's
        # per-slot delay estimate.
        tau = (1e-6 - 1e-6 / 8) / 2
        dmrs_frequency = spacing * torch.arange(
            0, 8 * 12, 2, dtype=self.real_dtype, device=self.device
        )
        data_frequency = spacing * torch.arange(
            -1, 8 * 12, dtype=self.real_dtype, device=self.device
        )
        static_shift = torch.exp(2j * torch.pi * tau * dmrs_frequency)
        static_unshift = torch.exp(-2j * torch.pi * tau * data_frequency)
        self.static_shift = torch.complex(
            static_shift.real.to(torch.float16).to(self.real_dtype),
            static_shift.imag.to(torch.float16).to(self.real_dtype),
        )
        self.static_unshift = torch.complex(
            static_unshift.real.to(torch.float16).to(self.real_dtype),
            static_unshift.imag.to(torch.float16).to(self.real_dtype),
        )
        # Selector 0's legacy 8-PRB-cluster kernel quantizes phase sequences
        # at their absolute carrier-frequency indices.  This is numerically
        # distinct from applying the equivalent local phase after LS
        # despreading, especially for the low-SNR AWGN edge TC7489.
        full_frequency = spacing * torch.arange(
            config.carrier.subcarriers + 1,
            dtype=self.real_dtype,
            device=self.device,
        )
        full_dmrs_frequency = spacing * torch.arange(
            1,
            config.carrier.subcarriers,
            2,
            dtype=self.real_dtype,
            device=self.device,
        )
        legacy_unshift = torch.exp(-2j * torch.pi * tau * full_frequency)
        legacy_grid_shift = torch.exp(2j * torch.pi * tau * full_dmrs_frequency)
        self.legacy_unshift = torch.complex(
            legacy_unshift.real.to(torch.float16).to(self.real_dtype),
            legacy_unshift.imag.to(torch.float16).to(self.real_dtype),
        )
        self.legacy_grid_shift = torch.complex(
            legacy_grid_shift.real.to(torch.float16).to(self.real_dtype),
            legacy_grid_shift.imag.to(torch.float16).to(self.real_dtype),
        )

    def run(
        self,
        receive_grid: torch.Tensor,
        dmrs_sequence: torch.Tensor,
        *,
        shared_moments: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> PuschChannelEstimate:
        if self._builtin_estimator is not None:
            return self._builtin_estimator.run(
                receive_grid, dmrs_sequence, shared_moments=shared_moments
            )
        config = self.config
        values = receive_grid.to(device=self.device, dtype=self.complex_dtype)
        sequence = dmrs_sequence.to(device=self.device, dtype=self.complex_dtype)
        if sequence.ndim == 1:
            sequence = sequence[:, None]
        if sequence.shape[1] != config.dmrs.max_length:
            raise ValueError("DMRS reference columns do not match maxLength")
        if self._prg_estimators:
            return self._run_per_prg(values, sequence, shared_moments=shared_moments)
        if self.dft is not None:
            estimate, sparse, delay, _ = self.dft.run(values, sequence)
            zero_complex = torch.zeros(1, dtype=self.complex_dtype, device=self.device)
            zero_real = torch.zeros(1, dtype=self.real_dtype, device=self.device)
            mean_delay = delay.mean().to(self.real_dtype).reshape(1)
            return PuschChannelEstimate(
                estimate=estimate.to(self.complex_dtype),
                ls_estimate=sparse.to(self.complex_dtype),
                r0=zero_complex,
                r1=zero_complex,
                delay_mean=mean_delay,
                delay_mean_microseconds=mean_delay
                * 1e6
                / config.carrier.subcarrier_spacing_hz,
                delay_spread_microseconds=zero_real,
                shift_sequence=zero_complex,
                shift_sequence4=zero_complex,
                unshift_sequence=zero_complex,
                unshift_sequence4=zero_complex,
            )
        if self.rkhs is not None:
            estimate = self.rkhs.run(values, sequence)
            zero_real = torch.zeros(1, dtype=self.real_dtype, device=self.device)
            zero_complex = torch.zeros(1, dtype=self.complex_dtype, device=self.device)
            return PuschChannelEstimate(
                estimate=estimate,
                ls_estimate=torch.zeros(
                    (
                        config.carrier.subcarriers,
                        config.allocation.layers,
                        config.channel.output_antennas,
                    ),
                    dtype=self.complex_dtype,
                    device=self.device,
                ),
                r0=zero_complex,
                r1=zero_complex,
                delay_mean=zero_real,
                delay_mean_microseconds=zero_real,
                delay_spread_microseconds=zero_real,
                shift_sequence=zero_complex,
                shift_sequence4=zero_complex,
                unshift_sequence=zero_complex,
                unshift_sequence4=zero_complex,
            )
        n_prb = config.allocation.rb_size
        start_prb = config.allocation.start_prb_one_based
        n_rx = config.channel.output_antennas
        n_layers = config.allocation.layers
        ports = tuple(port - 1 for port in config.dmrs.port_indices)
        dmrs_re = 12 * (start_prb - 1) + 2 * torch.arange(
            n_prb * 6, dtype=torch.int64, device=self.device
        )
        symbol_indices = self.symbol_indices
        grids = tuple(sorted({(port & 2) >> 1 for port in ports}))
        received = torch.stack(
            [values[dmrs_re + grid][:, symbol_indices, :] for grid in grids],
            dim=2,
        )
        legacy_standard_layout = (
            self._ext_estimate_func is None
            and config.receiver.channel_estimator == 0
            and n_prb % 4 == 0
            and n_prb >= 8
        )
        if legacy_standard_layout:
            phase_indices = 6 * (start_prb - 1) + torch.arange(
                n_prb * 6, dtype=torch.int64, device=self.device
            )
            phase_reference = self.legacy_grid_shift[phase_indices, None] * torch.conj(
                sequence
            )
            received = received * phase_reference[:, :, None, None]
        else:
            received = received * torch.conj(sequence)[:, :, None, None]
        combined = self._combine_pusch_dmrs_occ(
            n_prb=n_prb,
            n_layers=n_layers,
            n_rx=n_rx,
            ports=ports,
            grids=grids,
            config=config,
            received=received,
        )
        ls = torch.zeros(
            (config.carrier.subcarriers, n_layers, n_rx),
            dtype=self.complex_dtype,
            device=self.device,
        )
        ls[dmrs_re] = combined

        r0, r1 = self._estimate_pusch_dmrs_frequency_moments(
            n_prb=n_prb, combined=combined, n_layers=n_layers, n_rx=n_rx
        )
        if self._ext_estimate_func is not None:
            estimate = self._ext_estimate_func(combined, config=config)
            if estimate is None:
                self._builtin_estimator = PuschChannelEstimator(
                    config,
                    device=self.device,
                    complex_dtype=self.complex_dtype,
                    fast=self.fast,
                )
                return self._builtin_estimator.run(
                    receive_grid, dmrs_sequence, shared_moments=shared_moments
                )
            self._validate_custom_estimate(estimate)
            shared_r0, shared_r1 = (
                (r0, r1) if shared_moments is None else shared_moments
            )
            zero_real = torch.zeros(1, dtype=self.real_dtype, device=self.device)
            zero_complex = torch.zeros(1, dtype=self.complex_dtype, device=self.device)
            return PuschChannelEstimate(
                estimate=estimate,
                ls_estimate=ls,
                r0=shared_r0.reshape(1),
                r1=shared_r1.reshape(1),
                delay_mean=zero_real,
                delay_mean_microseconds=zero_real,
                delay_spread_microseconds=zero_real,
                shift_sequence=zero_complex,
                shift_sequence4=zero_complex,
                unshift_sequence=zero_complex,
                unshift_sequence4=zero_complex,
            )
        if config.receiver.channel_estimator == 0:
            estimate = self._mmse(
                ls,
                self.static_shift,
                self.static_unshift,
                legacy_standard_layout=legacy_standard_layout,
            )
            zero = torch.zeros(1, dtype=self.real_dtype, device=self.device)
            return PuschChannelEstimate(
                estimate=estimate,
                ls_estimate=ls,
                r0=r0.reshape(1),
                r1=r1.reshape(1),
                delay_mean=zero,
                delay_mean_microseconds=zero,
                delay_spread_microseconds=zero,
                shift_sequence=self.static_shift,
                shift_sequence4=self.static_shift[:24],
                unshift_sequence=self.static_unshift,
                unshift_sequence4=self.static_unshift[:49],
            )
        delay_r0, delay_r1 = (r0, r1) if shared_moments is None else shared_moments
        delay_mean, delay_mean_us, delay_spread_us, shift, unshift = (
            self._estimate_delay_and_phase(delay_r0, delay_r1)
        )
        estimate = self._mmse(ls, shift, unshift)
        return PuschChannelEstimate(
            estimate=estimate,
            ls_estimate=ls,
            # The full-slot LLS estimator reports the moments shared across
            # DMRS positions, not each position's pre-aggregation moments.
            r0=delay_r0.reshape(1),
            r1=delay_r1.reshape(1),
            delay_mean=delay_mean.reshape(1),
            delay_mean_microseconds=delay_mean_us.reshape(1),
            delay_spread_microseconds=delay_spread_us.reshape(1),
            shift_sequence=shift,
            shift_sequence4=shift[:24],
            unshift_sequence=unshift,
            unshift_sequence4=unshift[:49],
        )

    def _validate_custom_estimate(self, estimate: torch.Tensor) -> None:
        config = self.config
        if (
            config.dmrs.configuration_type != 0
            or config.dmrs.max_length != 1
            or config.transform_precoding
            or config.per_prg_channel_estimation_enabled
        ):
            raise ValueError(
                "custom channel estimator requires type-1, maxLength-1 DMRS, "
                "without transform precoding or per-PRG estimation"
            )
        shape = (
            config.channel.output_antennas,
            config.allocation.layers,
            config.carrier.subcarriers,
        )
        if not isinstance(estimate, torch.Tensor):
            raise TypeError("custom channel estimator must return a Tensor")
        if tuple(estimate.shape) != shape:
            raise ValueError(
                f"custom channel estimator shape: expected {shape}, got {tuple(estimate.shape)}"
            )
        if estimate.dtype != self.complex_dtype:
            raise ValueError(
                f"custom channel estimator dtype: expected {self.complex_dtype}, got {estimate.dtype}"
            )
        if estimate.device != self.symbol_indices.device:
            raise ValueError(
                f"custom channel estimator device: expected {self.symbol_indices.device}, got {estimate.device}"
            )
        if not bool(torch.isfinite(estimate).all()):
            raise ValueError("custom channel estimator returned non-finite values")
        first = 12 * (config.allocation.start_prb_one_based - 1)
        stop = first + 12 * config.allocation.rb_size
        if bool(torch.any(estimate[..., :first] != 0)) or bool(
            torch.any(estimate[..., stop:] != 0)
        ):
            raise ValueError(
                "custom channel estimator must return zeros outside the allocation"
            )

    def run_with_shared_moments(
        self,
        receive_grid: torch.Tensor,
        dmrs_sequence: torch.Tensor,
        initial: PuschChannelEstimate,
        shared_moments: tuple[torch.Tensor, torch.Tensor],
    ) -> PuschChannelEstimate:
        """Reuse custom inference while updating the reported shared moments."""
        if self._builtin_estimator is not None:
            return self._builtin_estimator.run_with_shared_moments(
                receive_grid, dmrs_sequence, initial, shared_moments
            )
        if self._ext_estimate_func is not None:
            return replace(
                initial,
                r0=shared_moments[0].reshape(1),
                r1=shared_moments[1].reshape(1),
            )
        if self.config.receiver.channel_estimator in (2, 4):
            return initial
        return self.run(receive_grid, dmrs_sequence, shared_moments=shared_moments)

    def _run_per_prg(
        self,
        values: torch.Tensor,
        sequence: torch.Tensor,
        *,
        shared_moments: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> PuschChannelEstimate:
        """Run LLS's selector-1 estimator independently for each PRG."""

        if (
            self.fast
            and self._prg_counts
            and len(set(self._prg_counts)) == 1
            and self._prg_counts[0] == 2
            and self.config.receiver.channel_estimator == 1
        ):
            return self._run_two_prg_batch(
                values, sequence, shared_moments=shared_moments
            )

        sequences = []
        dmrs_offset = 0
        for prb_count in self._prg_counts:
            dmrs_count = 6 * prb_count
            sequences.append(sequence[dmrs_offset : dmrs_offset + dmrs_count])
            dmrs_offset += dmrs_count
        initial = tuple(
            estimator.run(values, local_sequence)
            for estimator, local_sequence in zip(
                self._prg_estimators, sequences, strict=True
            )
        )
        local_moments = (
            torch.stack([value.r0.reshape(()) for value in initial]).mean(),
            torch.stack([value.r1.reshape(()) for value in initial]).mean(),
        )
        resolved_moments = local_moments if shared_moments is None else shared_moments
        results = tuple(
            estimator.run(
                values,
                local_sequence,
                shared_moments=resolved_moments,
            )
            for estimator, local_sequence in zip(
                self._prg_estimators, sequences, strict=True
            )
        )
        first = results[0]
        return PuschChannelEstimate(
            estimate=torch.stack([value.estimate for value in results]).sum(0),
            ls_estimate=torch.stack([value.ls_estimate for value in results]).sum(0),
            r0=resolved_moments[0].reshape(1),
            r1=resolved_moments[1].reshape(1),
            delay_mean=first.delay_mean,
            delay_mean_microseconds=first.delay_mean_microseconds,
            delay_spread_microseconds=first.delay_spread_microseconds,
            shift_sequence=first.shift_sequence,
            shift_sequence4=first.shift_sequence4,
            unshift_sequence=first.unshift_sequence,
            unshift_sequence4=first.unshift_sequence4,
        )

    def _run_two_prg_batch(
        self,
        values: torch.Tensor,
        sequence: torch.Tensor,
        *,
        shared_moments: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> PuschChannelEstimate:
        """Batch LLS's uniform two-PRB fast estimator across all PRGs."""

        config = self.config
        prg_count = len(self._prg_counts)
        n_layers = config.allocation.layers
        n_rx = config.channel.output_antennas
        dmrs_per_prg = 12
        starts = config.allocation.start_prb_one_based + 2 * torch.arange(
            prg_count, dtype=torch.int64, device=self.device
        )
        dmrs_re = (
            12 * (starts[:, None] - 1)
            + 2
            * torch.arange(dmrs_per_prg, dtype=torch.int64, device=self.device)[None]
        )
        references = sequence.reshape(prg_count, dmrs_per_prg, config.dmrs.max_length)
        symbols = self.symbol_indices
        ports = tuple(port - 1 for port in config.dmrs.port_indices)
        grids = tuple(sorted({(port & 2) >> 1 for port in ports}))
        received = torch.stack(
            [values[dmrs_re + grid][:, :, symbols, :] for grid in grids],
            dim=3,
        )
        received = received * torch.conj(references)[:, :, :, None, None]
        frequency_occ = torch.ones(
            dmrs_per_prg, dtype=self.real_dtype, device=self.device
        )
        frequency_occ[1::2] = -1
        combined = torch.zeros(
            (prg_count, dmrs_per_prg, n_layers, n_rx),
            dtype=self.complex_dtype,
            device=self.device,
        )
        for layer, port in enumerate(ports):
            grid_position = grids.index((port & 2) >> 1)
            if config.dmrs.max_length == 1:
                local = received[:, :, 0, grid_position]
            elif ((port & 4) >> 2) == 0:
                local = (
                    received[:, :, 0, grid_position] + received[:, :, 1, grid_position]
                ) / 2
            else:
                local = (
                    received[:, :, 0, grid_position] - received[:, :, 1, grid_position]
                ) / 2
            if port & 1:
                local = local * frequency_occ[None, :, None]
            combined[:, :, layer] = local

        correlation = (
            combined if n_layers == 1 else 0.5 * (combined[:, 0::2] + combined[:, 1::2])
        )
        valid_per_prb = 6
        local_r0 = (
            torch.sum(torch.conj(correlation) * correlation, dim=(1, 2, 3))
            / (valid_per_prb * 2)
            / n_layers
            / n_rx
        )
        local_r1 = (
            torch.sum(
                torch.conj(correlation[:, :-1]) * correlation[:, 1:],
                dim=(1, 2, 3),
            )
            / (valid_per_prb * 2 - 1)
            / n_layers
            / n_rx
        )
        moments = (
            (local_r0.mean(), local_r1.mean())
            if shared_moments is None
            else shared_moments
        )
        r0, r1 = moments
        delay_mean, delay_mean_us, delay_spread_us, shift, unshift = (
            self._estimate_delay_and_phase(r0, r1)
        )

        rotated = self._mmse_rotate(combined, shift[:dmrs_per_prg][None, :, None, None])
        local = self._mmse_filter("od,pdla->pola", self.weights["two_prb"], rotated)
        local = self._mmse_unshift(local, unshift[:25][None, :, None, None])
        estimate = torch.zeros(
            (n_rx, n_layers, config.carrier.subcarriers),
            dtype=self.complex_dtype,
            device=self.device,
        )
        estimate_re = (
            12 * (starts[:, None] - 1)
            + torch.arange(24, dtype=torch.int64, device=self.device)[None]
        )
        for layer, port in enumerate(ports):
            grid = (port & 2) >> 1
            selected = local[:, 1:, layer] if grid == 0 else local[:, :-1, layer]
            estimate[:, layer, estimate_re] = selected.permute(2, 0, 1).to(
                estimate.dtype
            )
        if config.dmrs.cdm_groups_without_data == 1:
            estimate = estimate * math.sqrt(2)

        ls = torch.zeros(
            (config.carrier.subcarriers, n_layers, n_rx),
            dtype=self.complex_dtype,
            device=self.device,
        )
        ls[dmrs_re] = combined
        return PuschChannelEstimate(
            estimate=estimate,
            ls_estimate=ls,
            r0=r0.reshape(1),
            r1=r1.reshape(1),
            delay_mean=delay_mean.reshape(1),
            delay_mean_microseconds=delay_mean_us.reshape(1),
            delay_spread_microseconds=delay_spread_us.reshape(1),
            shift_sequence=shift,
            shift_sequence4=shift[:24],
            unshift_sequence=unshift,
            unshift_sequence4=unshift[:49],
        )

    def _estimate_delay_and_phase(
        self, r0: torch.Tensor, r1: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Share delay quantization and phase generation without changing rounding."""
        config = self.config
        dmrs_sample_spacing = 2 if config.allocation.layers == 1 else 4
        delay_mean = -torch.angle(r1) / (2 * torch.pi * dmrs_sample_spacing)
        delay_spread = torch.sqrt(
            torch.clamp(2 * (1 - torch.abs(r1) / torch.real(r0)), min=0)
        ) / (2 * torch.pi * dmrs_sample_spacing)
        subcarrier_spacing_hz = 15e3 * 2**config.carrier.numerology
        delay_mean_us = delay_mean / subcarrier_spacing_hz * 1e6
        delay_spread_us = delay_spread / subcarrier_spacing_hz * 1e6
        delay_spread_levels_us = self.delay_spread_levels
        delay_spread_level_index = torch.searchsorted(
            delay_spread_levels_us, delay_spread_us
        ).clamp(max=delay_spread_levels_us.numel() - 1)
        delay_spread_us = delay_spread_levels_us.index_select(
            0, delay_spread_level_index.reshape(1)
        )[0]

        dmrs_frequency = subcarrier_spacing_hz * torch.arange(
            0, 8 * 12, 2, dtype=self.real_dtype, device=self.device
        )
        data_frequency = subcarrier_spacing_hz * torch.arange(
            -1, 8 * 12, dtype=self.real_dtype, device=self.device
        )
        # LLS's table boundary projects these phase sequences through
        # complex64 before the FP64 estimator consumes them.
        shift = torch.exp(2j * torch.pi * delay_mean_us * 1e-6 * dmrs_frequency)
        shift = shift.to(torch.complex64).to(self.complex_dtype)
        unshift = torch.exp(-2j * torch.pi * delay_mean_us * 1e-6 * data_frequency)
        unshift = unshift.to(torch.complex64).to(self.complex_dtype)
        return delay_mean, delay_mean_us, delay_spread_us, shift, unshift

    def _mmse(
        self,
        ls: torch.Tensor,
        shift: torch.Tensor,
        unshift: torch.Tensor,
        *,
        legacy_standard_layout: bool = False,
    ) -> torch.Tensor:
        n_prb = self.config.allocation.rb_size
        start_prb = self.config.allocation.start_prb_one_based
        output = torch.zeros_like(ls)
        if n_prb <= 3:
            return self._estimate_small_prb_pusch_mmse(
                ls=ls,
                shift=shift,
                unshift=unshift,
                start_prb=start_prb,
                n_prb=n_prb,
                output=output,
            )
        standard_layout = n_prb % 4 == 0 and n_prb >= 8
        segments = self._build_pusch_mmse_interpolation_segments(
            standard_layout, start_prb, n_prb
        )
        if (
            self.fast
            and standard_layout
            and not legacy_standard_layout
            and len(segments) > 2
        ):
            self._estimate_batched_pusch_mmse_middle_segments(
                ls, shift, unshift, output, segments[1:-1]
            )
            segments = [segments[0], segments[-1]]
        for weights, dmrs_start, estimate_start, estimate_count, trim in segments:
            dmrs_re = 12 * (dmrs_start - 1) + 2 * torch.arange(
                48 if standard_layout else 24,
                dtype=torch.int64,
                device=self.device,
            )
            estimate_re_start = 12 * (dmrs_start + estimate_start - 2)
            estimate_re_stop = 12 * (dmrs_start + estimate_start + estimate_count - 2)
            estimate_re = torch.arange(
                estimate_re_start,
                estimate_re_stop,
                dtype=torch.int64,
                device=self.device,
            )
            local_data = torch.arange(
                12 * (estimate_start - 1),
                12 * (estimate_start + estimate_count - 1) + 1,
                dtype=torch.int64,
                device=self.device,
            )
            rotated = (
                ls[dmrs_re]
                if legacy_standard_layout
                else self._mmse_rotate(
                    ls[dmrs_re], shift[: dmrs_re.numel(), None, None]
                )
            )
            local = self._mmse_filter("od,dla->ola", weights, rotated)
            if trim:
                local = local[12:]
            local_phase = (
                self.legacy_unshift[
                    torch.arange(
                        estimate_re_start,
                        estimate_re_stop + 1,
                        dtype=torch.int64,
                        device=self.device,
                    )
                ]
                if legacy_standard_layout
                else unshift[local_data]
            )
            local = self._mmse_unshift(local, local_phase[:, None, None])
            for layer, port in enumerate(self.config.dmrs.port_indices):
                grid = ((port - 1) & 2) >> 1
                output[estimate_re, layer] = (
                    local[1:, layer] if grid == 0 else local[:-1, layer]
                ).to(output.dtype)
        result = output.permute(2, 1, 0)
        return (
            result * math.sqrt(2)
            if self.config.dmrs.cdm_groups_without_data == 1
            else result
        )

    def _combine_pusch_dmrs_occ(
        self,
        n_prb: int,
        n_layers: int,
        n_rx: int,
        ports: tuple[int, ...],
        grids: tuple[int, ...],
        config: PuschCaseConfig,
        received: torch.Tensor,
    ) -> torch.Tensor:
        """Combine frequency and time OCC despread DMRS for every layer."""
        frequency_occ = torch.ones(n_prb * 6, dtype=self.real_dtype, device=self.device)
        frequency_occ[1::2] = -1
        combined = torch.zeros(
            (n_prb * 6, n_layers, n_rx), dtype=self.complex_dtype, device=self.device
        )
        for layer, port in enumerate(ports):
            grid_position = grids.index((port & 2) >> 1)
            if config.dmrs.max_length == 1:
                local = received[:, 0, grid_position]
            elif (port & 4) >> 2 == 0:
                local = (
                    received[:, 0, grid_position] + received[:, 1, grid_position]
                ) / 2
            else:
                local = (
                    received[:, 0, grid_position] - received[:, 1, grid_position]
                ) / 2
            if port & 1:
                local = local * frequency_occ[:, None]
            combined[:, layer] = local
        return combined

    def _estimate_pusch_dmrs_frequency_moments(
        self, n_prb: int, combined: torch.Tensor, n_layers: int, n_rx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Accumulate adjacent DMRS moments with the original cluster and sum order."""
        r0 = torch.zeros((), dtype=self.complex_dtype, device=self.device)
        r1 = torch.zeros((), dtype=self.complex_dtype, device=self.device)
        (standard_clusters, remainder) = divmod(n_prb, 4)
        cursor = 0
        if self.fast and standard_clusters:
            local = combined[: standard_clusters * 24].reshape(
                standard_clusters, 24, n_layers, n_rx
            )
            correlation = (
                local if n_layers == 1 else 0.5 * (local[:, 0::2] + local[:, 1::2])
            )
            r0 = r0 + torch.sum(torch.conj(correlation) * correlation)
            r1 = r1 + torch.sum(torch.conj(correlation[:, :-1]) * correlation[:, 1:])
            cursor = standard_clusters * 24
        else:
            for _ in range(standard_clusters):
                local = combined[cursor : cursor + 24]
                correlation = (
                    local if n_layers == 1 else 0.5 * (local[0::2] + local[1::2])
                )
                r0 = r0 + torch.sum(torch.conj(correlation) * correlation)
                r1 = r1 + torch.sum(torch.conj(correlation[:-1]) * correlation[1:])
                cursor += 24
        if remainder:
            local = combined[cursor : cursor + remainder * 6]
            correlation = local if n_layers == 1 else 0.5 * (local[0::2] + local[1::2])
            r0 = r0 + torch.sum(torch.conj(correlation) * correlation)
            r1 = r1 + torch.sum(torch.conj(correlation[:-1]) * correlation[1:])
        # Preserve the translated six-RE normalization for joint multi-layer
        # groups of at most three PRBs.
        valid_per_prb = 6 if n_layers == 1 or n_prb <= 3 else 3
        r0 = r0 / (valid_per_prb * n_prb) / n_layers / n_rx
        r1 = (
            r1
            / (
                (valid_per_prb * 4 - 1) * standard_clusters
                + (valid_per_prb * remainder - 1 if remainder else 0)
            )
            / n_layers
            / n_rx
        )
        return (r0, r1)

    def _mmse_rotate(self, ls: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        """Preserve MATLAB's double-times-single result rounding."""
        rotated = ls * phase
        return rotated.to(torch.complex64) if self._single_mmse_temporaries else rotated

    def _mmse_filter(
        self, equation: str, weights: torch.Tensor, rotated: torch.Tensor
    ) -> torch.Tensor:
        if self._single_mmse_temporaries:
            # The source kernel applies W to one BS-antenna/layer vector at a
            # time. Batched GEMM uses a different single-precision reduction.
            weights = weights.to(torch.complex64)
            vectors = rotated.movedim(-3, 0)
            columns = vectors.reshape(vectors.shape[0], -1)
            if rotated.device.type == "cuda":
                # Keep the reference matvec's ordered single accumulation;
                # cuBLAS GEMV uses a different parallel reduction.
                real_weights = weights.real[:, :, None]
                products = torch.complex(
                    real_weights * columns.real[None],
                    real_weights * columns.imag[None],
                )
                filtered = products[:, 0]
                for index in range(1, products.shape[1]):
                    filtered = filtered + products[:, index]
                return filtered.reshape(weights.shape[0], *vectors.shape[1:]).movedim(
                    0, -3
                )
            filtered = torch.stack(
                [
                    torch.mv(weights, columns[:, index].contiguous())
                    for index in range(columns.shape[1])
                ],
                dim=1,
            )
            return filtered.reshape(weights.shape[0], *vectors.shape[1:]).movedim(0, -3)
        return torch.einsum(equation, weights, rotated)

    def _mmse_unshift(self, local: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        if self._single_mmse_temporaries:
            phase = phase.to(torch.complex64)
            # MATLAB rounds the four single real products before adding them;
            # CUDA's native complex multiply can fuse these operations.
            return torch.complex(
                local.real * phase.real - local.imag * phase.imag,
                local.real * phase.imag + local.imag * phase.real,
            )
        return local * phase

    def _estimate_small_prb_pusch_mmse(
        self,
        ls: torch.Tensor,
        shift: torch.Tensor,
        unshift: torch.Tensor,
        start_prb: int,
        n_prb: int,
        output: torch.Tensor,
    ) -> torch.Tensor:
        """Interpolate one-to-three PRBs and preserve CDM-group output scaling."""
        dmrs_re = 12 * (start_prb - 1) + 2 * torch.arange(
            6 * n_prb, dtype=torch.int64, device=self.device
        )
        estimate_re = torch.arange(
            12 * (start_prb - 1),
            12 * (start_prb - 1 + n_prb),
            dtype=torch.int64,
            device=self.device,
        )
        rotated = self._mmse_rotate(ls[dmrs_re], shift[: dmrs_re.numel(), None, None])
        local = self._mmse_filter(
            "od,dla->ola",
            self.weights[{1: "one_prb", 2: "two_prb", 3: "three_prb"}[n_prb]],
            rotated,
        )
        local_data = torch.arange(
            0, 12 * n_prb + 1, dtype=torch.int64, device=self.device
        )
        local = self._mmse_unshift(local, unshift[local_data, None, None])
        for layer, port in enumerate(self.config.dmrs.port_indices):
            grid = (port - 1 & 2) >> 1
            output[estimate_re, layer] = (
                local[1:, layer] if grid == 0 else local[:-1, layer]
            ).to(output.dtype)
        result = output.permute(2, 1, 0)
        return (
            result * math.sqrt(2)
            if self.config.dmrs.cdm_groups_without_data == 1
            else result
        )

    def _build_pusch_mmse_interpolation_segments(
        self, standard_layout: bool, start_prb: int, n_prb: int
    ) -> list[tuple[torch.Tensor, int, int, int, int]]:
        """Build lower, middle and upper windows in their original write order.

        Each segment contains weights, the first DMRS PRB, the first local
        output PRB, the output PRB count, and an odd-tail trim flag. PRB
        positions are one-based.
        """
        if standard_layout:
            # Eight-PRB DMRS windows produce four output PRBs at a time.
            segments = [(self.weights["standard_lower"], start_prb, 1, 4, 0)]
            middle_count = (n_prb - 8) // 4
            for cluster_index in range(1, middle_count + 1):
                dmrs_start_prb = start_prb + 4 * cluster_index - 2
                segments.append(
                    (self.weights["standard_middle"], dmrs_start_prb, 3, 4, 0)
                )
            segments.append(
                (self.weights["standard_upper"], start_prb + n_prb - 8, 5, 4, 0)
            )
            return segments

        # Four-PRB DMRS windows produce two output PRBs. An odd allocation
        # ends with one output PRB, after trimming the upper filter by one PRB.
        has_odd_tail = n_prb % 2
        middle_count = (n_prb - 4 + has_odd_tail) // 2
        segments = [(self.weights["lower"], start_prb, 1, 2, 0)]
        for cluster_index in range(1, middle_count + 1):
            dmrs_start_prb = start_prb + 2 * cluster_index - 1
            segments.append((self.weights["middle"], dmrs_start_prb, 2, 2, 0))
        upper_start_prb = 4 if has_odd_tail else 3
        upper_prb_count = 1 if has_odd_tail else 2
        segments.append(
            (
                self.weights["upper"],
                start_prb + n_prb - 4,
                upper_start_prb,
                upper_prb_count,
                has_odd_tail,
            )
        )
        return segments

    def _estimate_batched_pusch_mmse_middle_segments(
        self,
        ls: torch.Tensor,
        shift: torch.Tensor,
        unshift: torch.Tensor,
        output: torch.Tensor,
        middle: list[tuple[torch.Tensor, int, int, int, int]],
    ) -> None:
        """Write the supplied middle-segment channel estimates into output."""
        first_start = middle[0][1]
        start_step = middle[1][1] - first_start if len(middle) > 1 else 1
        starts = first_start + start_step * torch.arange(
            len(middle), dtype=torch.int64, device=self.device
        )
        dmrs_re = (
            12 * (starts[:, None] - 1)
            + 2 * torch.arange(48, dtype=torch.int64, device=self.device)[None]
        )
        estimate_re = (
            12 * (starts[:, None] + 1)
            + torch.arange(48, dtype=torch.int64, device=self.device)[None]
        )
        rotated = self._mmse_rotate(ls[dmrs_re], shift[:48][None, :, None, None])
        local = self._mmse_filter(
            "od,sdla->sola", self.weights["standard_middle"], rotated
        )
        local = self._mmse_unshift(local, unshift[24:73][None, :, None, None])
        for layer, port in enumerate(self.config.dmrs.port_indices):
            grid = (port - 1 & 2) >> 1
            selected = local[:, 1:, layer] if grid == 0 else local[:, :-1, layer]
            output[estimate_re, layer] = selected.to(output.dtype)


__all__ = [
    "PuschChannelEstimate",
    "PuschChannelEstimator",
]

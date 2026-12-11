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

"""GPU-native PUSCH RKHS selector-2 channel estimation from LLS."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import torch
from numpy.typing import NDArray

from .config import PuschCaseConfig


@dataclass(frozen=True, slots=True)
class RkhsPrbParameters:
    n_zp_dmrs_sc: int
    zp_index: int
    n_cp_intervals: int
    sum_eigenvalues: float
    half_correlation: NDArray[np.complex128]


@dataclass(frozen=True, slots=True)
class RkhsFftParameters:
    second_stage_size: int
    twiddle_factors: NDArray[np.complex128]
    permutation: NDArray[np.int64]
    n_zp_dmrs_sc: int


@dataclass(frozen=True, slots=True)
class PuschRkhsTables:
    eigenvector_basis_changes: tuple[NDArray[np.generic], ...]
    correlations: tuple[NDArray[np.complex128], ...]
    padded_eigenvectors: tuple[NDArray[np.float64], ...]
    eigenvalues: tuple[NDArray[np.float64], ...]
    interpolation_basis: tuple[NDArray[np.complex128], ...]
    interpolation_vectors: tuple[NDArray[np.float64], ...]
    prb_parameters: tuple[RkhsPrbParameters, ...]
    fft_parameters: tuple[RkhsFftParameters, ...]
    eigen_count: int = 3
    padded_eigen_count: int = 6
    interpolation_eigen_count: int = 6
    hamming_enabled: bool = True


def _sinc(values: NDArray[np.float64]) -> NDArray[np.float64]:
    source = np.asarray(values, dtype=np.float64)
    result = np.ones_like(source)
    nonzero = source != 0
    result[nonzero] = np.sin(np.pi * source[nonzero]) / (np.pi * source[nonzero])
    return result


def _largest_eigenpairs(
    matrix: NDArray[np.float64], count: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    values, vectors = np.linalg.eigh(matrix)
    indices = np.argsort(values)[-count:][::-1]
    return vectors[:, indices], values[indices]


def _bit_reverse_order(size: int) -> NDArray[np.int64]:
    if size <= 1:
        return np.arange(size, dtype=np.int64)
    width = math.ceil(math.log2(size))
    return np.asarray(
        [int(f"{value:0{width}b}"[::-1], 2) for value in range(size)],
        dtype=np.int64,
    )


@lru_cache(maxsize=1)
def derive_pusch_rkhs_tables() -> PuschRkhsTables:
    """Derive LLS's deterministic 1..64-PRB RKHS coefficient tables."""

    padded_sizes = (32, 64, 128, 256, 512, 1024)
    padded_eigenvectors: list[NDArray[np.float64]] = []
    interpolation_vectors: list[NDArray[np.float64]] = []
    fft_parameters: list[RkhsFftParameters] = []
    for padded_size in padded_sizes:
        dmrs = np.arange(padded_size, dtype=np.float64).reshape(-1, 1)
        vectors, _ = _largest_eigenpairs(_sinc((dmrs - dmrs.T) / padded_size), 6)
        padded_eigenvectors.append(vectors.T)

        interpolation = (np.arange(-1, 2 * padded_size, dtype=np.float64) / 2).reshape(
            -1, 1
        )
        vectors, values = _largest_eigenpairs(
            _sinc((interpolation - interpolation.T) / padded_size), 6
        )
        interpolation_vectors.append(vectors @ np.diag(np.sqrt(values)))

        second_size = math.floor(padded_size / 32)
        time = np.arange(32).reshape(-1, 1)
        frequency = np.arange(second_size).reshape(1, -1)
        fft_parameters.append(
            RkhsFftParameters(
                second_stage_size=second_size,
                twiddle_factors=np.exp(-2j * np.pi * time * frequency / padded_size),
                permutation=_bit_reverse_order(second_size),
                n_zp_dmrs_sc=padded_size,
            )
        )

    correlations: list[NDArray[np.complex128]] = []
    basis_changes: list[NDArray[np.generic]] = []
    eigenvalues_table: list[NDArray[np.float64]] = []
    interpolation_basis: list[NDArray[np.complex128]] = []
    prb_parameters: list[RkhsPrbParameters] = []
    for prb_count in range(1, 65):
        dmrs_count = prb_count * 6
        exponent_extra = 2 if prb_count <= 4 else 1
        padded_size = min(
            2 ** (math.ceil(math.log2(dmrs_count)) + exponent_extra), 2048
        )
        dmrs = np.arange(dmrs_count, dtype=np.float64).reshape(-1, 1)
        vectors, values = _largest_eigenpairs(_sinc((dmrs - dmrs.T) / padded_size), 3)
        eigenvalues_table.append(values)

        padded_index = int(math.log2(padded_size) - 5)
        padded_vectors = padded_eigenvectors[padded_index].T
        change, *_ = np.linalg.lstsq(
            padded_vectors[:dmrs_count, :], vectors, rcond=None
        )
        basis_changes.append(change.T)

        cp_count = math.floor(padded_size * 0.1386)
        correlation = np.empty((padded_size, 3, 3), dtype=np.complex128)
        for row in range(3):
            for column in range(3):
                correlation[:, row, column] = (
                    np.fft.ifft(
                        np.conj(vectors[:, row]) * vectors[:, column],
                        n=padded_size,
                    )
                    * padded_size
                )
        half_correlation = np.squeeze(correlation[padded_size // 2])
        correlations.append(np.transpose(correlation, (1, 2, 0))[:, :, :cp_count])

        interpolation_vector = interpolation_vectors[padded_index]
        dmrs_indices = 2 * np.arange(dmrs_count) + 1
        embedded = np.zeros((2 * padded_size + 1, 3), dtype=np.complex128)
        embedded[dmrs_indices] = vectors
        interpolation_basis.append(
            interpolation_vector.conj().T @ embedded @ np.diag(values**-1)
        )
        prb_parameters.append(
            RkhsPrbParameters(
                n_zp_dmrs_sc=padded_size,
                zp_index=padded_index,
                n_cp_intervals=cp_count,
                sum_eigenvalues=float(np.sum(values)),
                half_correlation=half_correlation,
            )
        )
    return PuschRkhsTables(
        eigenvector_basis_changes=tuple(basis_changes),
        correlations=tuple(correlations),
        padded_eigenvectors=tuple(padded_eigenvectors),
        eigenvalues=tuple(eigenvalues_table),
        interpolation_basis=tuple(interpolation_basis),
        interpolation_vectors=tuple(interpolation_vectors),
        prb_parameters=tuple(prb_parameters),
        fft_parameters=tuple(fft_parameters),
    )


class PuschRkhsEstimator:
    """Prepared single-UE RKHS estimator retaining all numerical work on GPU."""

    def _prepare_wide_allocation(self, config: PuschCaseConfig):
        """Prepare the existing 64-PRB blocks, shared tables, seams, and weights."""
        # Match MATLAB's 64-PRB compute blocks.  The last input block
        # overlaps its predecessor, but publishes only its edge PRBs.
        block_width = 64
        block_count = math.ceil(config.allocation.rb_size / block_width)
        blocks = []
        block_estimators: dict[int, PuschRkhsEstimator] = {}
        block_template: PuschRkhsEstimator | None = None
        for index in range(block_count):
            output_prb = index * block_width
            input_prb = min(output_prb, config.allocation.rb_size - block_width)
            output_count = min(block_width, config.allocation.rb_size - output_prb)
            allocation = replace(
                config.allocation,
                rb_start=config.allocation.rb_start + input_prb,
                start_prb_one_based=(config.allocation.start_prb_one_based + input_prb),
                rb_size=block_width,
            )
            estimator = PuschRkhsEstimator(
                replace(config, allocation=allocation),
                device=self.device,
                complex_dtype=self.complex_dtype,
                shared_tables=block_template,
            )
            if block_template is None:
                block_template = estimator
            block_estimators[input_prb] = estimator
            blocks.append((input_prb, output_prb, output_count, estimator))
        self._blocks = tuple(blocks)
        # Independent 64-PRB reconstructions have their largest error at
        # the joins.  Reconstruct each join from a centered window,
        # before full-allocation pilot-residual refinement.  Keep the
        # MATLAB block layout for the baseline.
        seam_blocks = []
        for seam_prb in range(block_width, config.allocation.rb_size, block_width):
            input_prb = min(
                seam_prb - block_width // 2,
                config.allocation.rb_size - block_width,
            )
            allocation = replace(
                config.allocation,
                rb_start=config.allocation.rb_start + input_prb,
                start_prb_one_based=(config.allocation.start_prb_one_based + input_prb),
                rb_size=block_width,
            )
            estimator = block_estimators.get(input_prb)
            if estimator is None:
                estimator = PuschRkhsEstimator(
                    replace(config, allocation=allocation),
                    device=self.device,
                    complex_dtype=self.complex_dtype,
                    shared_tables=block_template,
                )
            seam_blocks.append((seam_prb, input_prb, estimator))
        self._seam_blocks = tuple(seam_blocks)
        seam_radius_prb = 32
        self._seam_weights = tuple(
            (
                1
                - (
                    torch.arange(
                        12 * max(0, seam_prb - seam_radius_prb),
                        12 * min(seam_prb + seam_radius_prb, config.allocation.rb_size),
                        dtype=self.real_dtype,
                        device=self.device,
                    )
                    / 12
                    - (seam_prb - 0.5)
                ).abs()
                / seam_radius_prb
            ).clamp(0, 1)
            for seam_prb, _input_prb, _estimator in self._seam_blocks
        )

    def __init__(
        self,
        config: PuschCaseConfig,
        *,
        device: torch.device | str,
        complex_dtype: torch.dtype = torch.complex128,
        shared_tables: PuschRkhsEstimator | None = None,
        batch_windows: bool | None = None,
    ) -> None:
        if len(config.dmrs.symbols) != config.dmrs.max_length:
            raise ValueError("one RKHS estimator owns exactly one DMRS position")
        self.config = config
        self.device = torch.device(device)
        if complex_dtype not in (torch.complex64, torch.complex128):
            raise ValueError("RKHS dtype must be complex64 or complex128")
        self.complex_dtype = complex_dtype
        self.real_dtype = (
            torch.float32 if complex_dtype == torch.complex64 else torch.float64
        )
        self.batch_windows = (
            self.device.type == "cuda" and self.complex_dtype == torch.complex64
            if batch_windows is None
            else batch_windows
        )
        self._blocks: tuple[tuple[int, int, int, PuschRkhsEstimator], ...] = ()
        self._seam_blocks: tuple[tuple[int, int, PuschRkhsEstimator], ...] = ()
        self._seam_weights: tuple[torch.Tensor, ...] = ()
        if config.allocation.rb_size > 64:
            self._prepare_wide_allocation(config)
            return
        if shared_tables is not None:
            if (
                shared_tables.config.allocation.rb_size != config.allocation.rb_size
                or shared_tables.device != self.device
                or shared_tables.complex_dtype != self.complex_dtype
            ):
                raise ValueError(
                    "shared RKHS tables require matching geometry and dtype"
                )
            self.n_zp = shared_tables.n_zp
            self.n_cp = shared_tables.n_cp
            self.sum_eigenvalues = shared_tables.sum_eigenvalues
            self.eigenvectors = shared_tables.eigenvectors
            self.correlation = shared_tables.correlation
            self.covariance_by_interval = shared_tables.covariance_by_interval
            self.interpolation_basis = shared_tables.interpolation_basis
            self.interpolation_vectors = shared_tables.interpolation_vectors
            self.eigenvalues = shared_tables.eigenvalues
            self.interpolation_rows = shared_tables.interpolation_rows
            self.interpolation_frequencies = shared_tables.interpolation_frequencies
            self.hamming_window = shared_tables.hamming_window
            self.interval_axis = shared_tables.interval_axis
            self.noise_indices = shared_tables.noise_indices
            self.signal_indices = shared_tables.signal_indices
            return
        tables = derive_pusch_rkhs_tables()
        index = config.allocation.rb_size - 1
        parameters = tables.prb_parameters[index]
        dtype = self.complex_dtype
        self.n_zp = parameters.n_zp_dmrs_sc
        self.n_cp = parameters.n_cp_intervals
        self.sum_eigenvalues = parameters.sum_eigenvalues
        self.eigenvectors = (
            torch.as_tensor(
                tables.eigenvector_basis_changes[index],
                dtype=dtype,
                device=self.device,
            )
            @ torch.as_tensor(
                tables.padded_eigenvectors[parameters.zp_index],
                dtype=dtype,
                device=self.device,
            )[:, : 6 * config.allocation.rb_size]
        )
        self.correlation = torch.as_tensor(
            tables.correlations[index], dtype=dtype, device=self.device
        )
        self.interpolation_basis = torch.as_tensor(
            tables.interpolation_basis[index], dtype=dtype, device=self.device
        )
        self.interpolation_vectors = torch.as_tensor(
            tables.interpolation_vectors[parameters.zp_index],
            dtype=dtype,
            device=self.device,
        )
        self.eigenvalues = torch.as_tensor(
            tables.eigenvalues[index], dtype=self.real_dtype, device=self.device
        ).reshape(3)
        n_sc = 12 * config.allocation.rb_size
        self.interpolation_rows = tuple(
            self.interpolation_vectors[
                torch.arange(1 - grid, n_sc + 1 - grid, device=self.device)
            ]
            for grid in range(2)
        )
        self.interpolation_frequencies = tuple(
            torch.arange(
                -grid,
                n_sc - grid,
                dtype=self.real_dtype,
                device=self.device,
            )
            / 2
            for grid in range(2)
        )
        n_dmrs_sc = 6 * config.allocation.rb_size
        hamming_axis = torch.arange(
            n_dmrs_sc, dtype=self.real_dtype, device=self.device
        )
        self.hamming_window = 0.54 - 0.46 * torch.cos(
            2 * torch.pi * hamming_axis / (n_dmrs_sc - 1)
        )
        self.interval_axis = torch.arange(self.n_cp, device=self.device)
        interval_difference = self.interval_axis[None, :] - self.interval_axis[:, None]
        covariance = self.correlation[:, :, interval_difference.abs()]
        self.covariance_by_interval = (
            torch.where(
                (interval_difference < 0)[None, None],
                covariance.conj(),
                covariance,
            )
            .permute(2, 0, 1, 3)
            .contiguous()
        )
        rolloff = max(math.floor((self.n_zp / 2 - self.n_cp) / 4), 3)
        self.noise_indices = tuple(
            focc * self.n_zp // 2
            + torch.arange(
                self.n_cp + rolloff,
                self.n_zp // 2 - rolloff,
                device=self.device,
            )
            for focc in range(2)
        )
        self.signal_indices = tuple(
            focc * self.n_zp // 2 + self.interval_axis for focc in range(2)
        )

    def _interpolate(
        self,
        coefficients: torch.Tensor,
        interval_indices: torch.Tensor,
        grid_indices: tuple[int, ...],
    ) -> torch.Tensor:
        """Reconstruct all antennas and intervals with batched interpolation."""

        _, n_rx, n_layers, n_intervals = coefficients.shape
        n_sc = 12 * self.config.allocation.rb_size
        estimate = torch.empty(
            (n_layers, n_rx, n_sc),
            dtype=self.complex_dtype,
            device=self.device,
        )
        for layer, grid in enumerate(grid_indices):
            interpolation = self.interpolation_basis @ coefficients[
                :, :, layer, :
            ].reshape(3, n_rx * n_intervals)
            interpolated = (self.interpolation_rows[grid] @ interpolation).reshape(
                n_sc, n_rx, n_intervals
            )
            wave = torch.exp(
                -2j
                * torch.pi
                * self.interpolation_frequencies[grid][None, :]
                * interval_indices[:, None]
                / self.n_zp
            )
            estimate[layer] = torch.sum(interpolated * wave.T[:, None, :], dim=-1).T
        return estimate

    def _interpolate_batched(
        self,
        coefficients: torch.Tensor,
        interval_indices: torch.Tensor,
        grid_indices: tuple[int, ...],
    ) -> torch.Tensor:
        """Interpolate independent 64-PRB windows without serial GPU launches."""

        batches, _, n_rx, n_layers, n_intervals = coefficients.shape
        n_sc = 12 * self.config.allocation.rb_size
        estimate = torch.empty(
            (batches, n_layers, n_rx, n_sc),
            dtype=self.complex_dtype,
            device=self.device,
        )
        for layer, grid in enumerate(grid_indices):
            interpolation = torch.matmul(
                self.interpolation_basis,
                coefficients[:, :, :, layer, :].reshape(batches, 3, n_rx * n_intervals),
            )
            interpolated = torch.matmul(
                self.interpolation_rows[grid],
                interpolation,
            ).reshape(batches, n_sc, n_rx, n_intervals)
            wave = torch.exp(
                -2j
                * torch.pi
                * self.interpolation_frequencies[grid][None, None, :]
                * interval_indices[:, :, None]
                / self.n_zp
            )
            estimate[:, layer] = torch.sum(
                interpolated * wave.transpose(1, 2)[:, :, None, :], dim=-1
            ).transpose(1, 2)
        return estimate

    def _run_batched_windows(
        self,
        received: torch.Tensor,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        """Run equal-geometry RKHS windows in one graph-safe delay search.

        ``received`` has axes (window, subcarrier, antenna). The window axis
        remains independent through peak selection and residual subtraction.
        """

        config = self.config
        batches, n_sc, n_rx = received.shape
        n_layers = config.allocation.layers
        n_dmrs_sc = n_sc // 2
        ports = tuple(port - 1 for port in config.dmrs.port_indices)
        grid_indices = tuple((port & 2) >> 1 for port in ports)
        projection = torch.zeros(
            (batches, 3, n_rx, n_layers, self.n_cp),
            dtype=self.complex_dtype,
            device=self.device,
        )
        total_noise = torch.zeros(
            batches,
            dtype=self.real_dtype,
            device=self.device,
        )
        rolloff = max(math.floor((self.n_zp / 2 - self.n_cp) / 4), 3)
        noise_count = n_layers * (self.n_zp / 2 - self.n_cp - 2 * rolloff) * n_rx
        for grid in range(2):
            layers = [
                layer
                for layer, grid_index in enumerate(grid_indices)
                if grid_index == grid
            ]
            grid_received = received[:, grid::2, :]
            if not layers:
                if config.dmrs.cdm_groups_without_data == 2:
                    total_noise += grid_received.abs().square().sum(dim=(1, 2))
                continue
            removed = reference[:, :, 0].conj()[:, :, None] * grid_received
            focc_layers = {ports[layer] & 1: layer for layer in layers}
            noise_workspace = torch.zeros(
                (batches, n_rx, self.n_zp),
                dtype=self.complex_dtype,
                device=self.device,
            )
            noise_workspace[:, :, :n_dmrs_sc] = (
                removed * self.hamming_window[None, :, None]
            ).transpose(1, 2)
            noise_workspace = (
                torch.fft.ifft(noise_workspace, n=self.n_zp, dim=-1) * self.n_zp
            )
            for focc in focc_layers:
                total_noise += (
                    noise_workspace[:, :, self.noise_indices[focc]]
                    .abs()
                    .square()
                    .sum(dim=(1, 2))
                )

            workspace = torch.zeros(
                (batches, 3, n_rx, self.n_zp),
                dtype=self.complex_dtype,
                device=self.device,
            )
            workspace[:, :, :, :n_dmrs_sc] = (
                self.eigenvectors.conj()[None, :, None, :]
                * removed.transpose(1, 2)[:, None, :, :]
            )
            workspace = torch.fft.ifft(workspace, n=self.n_zp, dim=-1) * self.n_zp
            for focc, layer in focc_layers.items():
                projection[:, :, :, layer, :] = workspace[
                    :, :, :, self.signal_indices[focc]
                ]

        noise = total_noise / ((0.3974 * n_dmrs_sc + 0.0032) * noise_count)
        flat_two_layer = torch.zeros(
            batches,
            dtype=torch.bool,
            device=self.device,
        )
        if (
            config.allocation.rb_size >= 32
            and n_layers == 2
            and config.dmrs.cdm_groups_without_data == 2
            and config.dmrs.port_indices == (1, 2)
        ):
            pilot = received[:, ::2, :]
            unused = received[:, 1::2, :]
            pilot_scale = math.sqrt(2 ** (config.dmrs.cdm_groups_without_data - 1))
            ls = (
                reference[:, :, 0].conj()[:, :, None] * pilot / pilot_scale
            ).transpose(1, 2)
            separated = torch.stack(
                (
                    (ls[:, :, 0::2] + ls[:, :, 1::2]) / 2,
                    (ls[:, :, 0::2] - ls[:, :, 1::2]) / 2,
                ),
                dim=2,
            )
            variation = (
                (separated - separated.mean(dim=-1, keepdim=True))
                .abs()
                .square()
                .mean(dim=(1, 3))
            )
            unused_noise = unused.abs().square().mean(dim=(1, 2))
            separated_noise = unused_noise / (2 * pilot_scale**2)
            tiny = torch.finfo(self.real_dtype).tiny
            flatness = variation.max(dim=1).values / separated_noise.clamp(min=tiny)
            pilot_power = pilot.abs().square().mean(dim=(1, 2))
            measured_snr_db = 10 * torch.log10(
                (pilot_power - unused_noise).clamp(min=tiny)
                / unused_noise.clamp(min=tiny)
            )
            flat_two_layer = (flatness <= 2.0) & (measured_snr_db >= 15.0)

        residual = projection.clone()
        interval_indices = torch.zeros(
            (batches, self.n_cp),
            dtype=torch.int64,
            device=self.device,
        )
        coefficients = torch.zeros_like(projection)
        selected_intervals = torch.zeros(
            (batches, self.n_cp),
            dtype=torch.bool,
            device=self.device,
        )
        active = torch.ones(batches, dtype=torch.bool, device=self.device)
        eigenvalues = self.eigenvalues[None, :, None, None, None]
        selection_threshold = 3.0 * noise * n_layers * n_rx
        eig = self.eigenvalues[None, :, None, None]
        for interval_count in range(self.n_cp):
            weighted_power = eigenvalues * residual.abs().square()
            psd = weighted_power.sum(dim=1)
            psd = torch.clamp(
                psd / (n_dmrs_sc * self.sum_eigenvalues)
                - noise[:, None, None, None] / n_dmrs_sc,
                min=0,
            )
            correlation = weighted_power.sum(dim=(1, 2, 3)) / self.sum_eigenvalues
            correlation = torch.where(
                selected_intervals, torch.zeros_like(correlation), correlation
            )
            update = torch.argmax(correlation, dim=1)
            peak = correlation.gather(1, update[:, None]).squeeze(1)
            accepted = (
                active
                & (peak > selection_threshold)
                & ((interval_count == 0) | ~flat_two_layer)
            )
            active = accepted
            selector = update[:, None, None, None, None].expand(
                batches, 3, n_rx, n_layers, 1
            )
            local = residual.gather(-1, selector).squeeze(-1)
            power = psd.gather(
                -1,
                update[:, None, None, None].expand(batches, n_rx, n_layers, 1),
            ).squeeze(-1)[:, None]
            coefficient = (
                eig * power / (eig * power + noise[:, None, None, None]) * local
            )
            coefficient = coefficient * accepted[:, None, None, None].to(
                coefficient.dtype
            )
            interval_indices[:, interval_count].copy_(update)
            coefficients[..., interval_count].copy_(coefficient)
            selected_intervals = selected_intervals | (
                torch.nn.functional.one_hot(update, num_classes=self.n_cp).bool()
                & accepted[:, None]
            )
            covariance = self.covariance_by_interval.index_select(0, update)
            residual -= torch.einsum("bafi,bfAL->baALi", covariance, coefficient)

        estimate = self._interpolate_batched(
            coefficients, interval_indices, grid_indices
        )
        estimate /= math.sqrt(2 ** (config.dmrs.cdm_groups_without_data - 1))
        return estimate.permute(0, 2, 1, 3)

    def _run_window_batch(
        self,
        values: torch.Tensor,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        """Assemble base and seam outputs from independent batched windows."""

        config = self.config
        allocation_start = 12 * (config.allocation.start_prb_one_based - 1)
        window_starts = tuple(
            dict.fromkeys(
                [input_prb for input_prb, _, _, _ in self._blocks]
                + [input_prb for _, input_prb, _ in self._seam_blocks]
            )
        )
        window_index = {start: index for index, start in enumerate(window_starts)}
        dmrs_symbol = config.dmrs.symbols[0] - 1
        received_windows = torch.stack(
            [
                values[
                    allocation_start + 12 * start : allocation_start
                    + 12 * (start + 64),
                    dmrs_symbol,
                    :,
                ]
                for start in window_starts
            ]
        )
        reference_windows = torch.stack(
            [reference[6 * start : 6 * (start + 64)] for start in window_starts]
        )
        windows = self._blocks[0][3]._run_batched_windows(
            received_windows, reference_windows
        )
        full = torch.zeros(
            (
                config.channel.output_antennas,
                config.allocation.layers,
                config.carrier.subcarriers,
            ),
            dtype=self.complex_dtype,
            device=self.device,
        )
        for input_prb, output_prb, output_count, _estimator in self._blocks:
            first = allocation_start + 12 * output_prb
            last = first + 12 * output_count
            local = 12 * (output_prb - input_prb)
            full[:, :, first:last] = windows[
                window_index[input_prb], :, :, local : local + 12 * output_count
            ]
        seam_radius_prb = 32
        for (seam_prb, input_prb, _estimator), weight in zip(
            self._seam_blocks, self._seam_weights, strict=True
        ):
            low_prb = max(0, seam_prb - seam_radius_prb)
            high_prb = min(seam_prb + seam_radius_prb, config.allocation.rb_size)
            first = allocation_start + 12 * low_prb
            last = allocation_start + 12 * high_prb
            local = 12 * (low_prb - input_prb)
            block = windows[window_index[input_prb], :, :, local : local + last - first]
            full[:, :, first:last] = (
                full[:, :, first:last] * (1 - weight) + block * weight
            )
        if (
            config.allocation.layers == 1
            and config.dmrs.cdm_groups_without_data == 2
            and config.dmrs.port_indices == (1,)
        ):
            return self._refine_single_layer_high_snr(full, values, reference)
        if (
            config.allocation.layers == 2
            and config.dmrs.cdm_groups_without_data == 2
            and config.dmrs.port_indices == (1, 2)
        ):
            return self._refine_two_layer_high_snr(full, values, reference)
        return full

    @staticmethod
    def _smooth_pilot_residual(residual: torch.Tensor, window: int) -> torch.Tensor:
        shape = residual.shape
        padding = (window // 2, window // 2)
        real = torch.nn.functional.avg_pool1d(
            torch.nn.functional.pad(
                residual.real.reshape(-1, 1, shape[-1]),
                padding,
                mode="replicate",
            ),
            window,
            stride=1,
        )
        imag = torch.nn.functional.avg_pool1d(
            torch.nn.functional.pad(
                residual.imag.reshape(-1, 1, shape[-1]),
                padding,
                mode="replicate",
            ),
            window,
            stride=1,
        )
        return torch.complex(real, imag).reshape(shape)

    def _flat_two_layer_pilots(
        self, received: torch.Tensor, reference: torch.Tensor
    ) -> torch.Tensor:
        """Recognize a frequency-flat two-layer channel without model labels.

        Adjacent fOCC pilot pairs separate the layers.  After removing each
        antenna/layer mean, a flat channel has only pilot noise left.  The
        unused CDM grid supplies an independent noise-power estimate.
        """

        pilot = received[::2]
        unused = received[1::2]
        pilot_scale = math.sqrt(2 ** (self.config.dmrs.cdm_groups_without_data - 1))
        ls = (torch.conj(reference[:, 0, None]) * pilot / pilot_scale).T
        separated = torch.stack(
            (
                (ls[:, 0::2] + ls[:, 1::2]) / 2,
                (ls[:, 0::2] - ls[:, 1::2]) / 2,
            ),
            dim=1,
        )
        variation = torch.mean(
            torch.abs(separated - separated.mean(dim=-1, keepdim=True)) ** 2,
            dim=(0, 2),
        )
        unused_noise = torch.mean(torch.abs(unused) ** 2)
        separated_noise = unused_noise / (2 * pilot_scale**2)
        tiny = torch.finfo(self.real_dtype).tiny
        flatness = torch.max(variation) / separated_noise.clamp(min=tiny)
        pilot_power = torch.mean(torch.abs(pilot) ** 2)
        measured_snr_db = 10 * torch.log10(
            (pilot_power - unused_noise).clamp(min=tiny) / unused_noise.clamp(min=tiny)
        )
        # Require at most twice the independent noise prediction, and only
        # trust the decision where the pilots have adequate signal power.
        return (flatness <= 2.0) & (measured_snr_db >= 15.0)

    def _refine_single_layer_high_snr(
        self,
        estimate: torch.Tensor,
        received: torch.Tensor,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        """Recover smooth pilot residuals left by independent RKHS blocks.

        The unused DMRS grid provides a noise-only reference.  A correction
        is admitted only when its smoothed power exceeds the expected pilot
        noise and the measured SNR is high enough to expose RKHS model bias.
        """

        config = self.config
        first = 12 * (config.allocation.start_prb_one_based - 1)
        last = first + 12 * config.allocation.rb_size
        symbol = config.dmrs.symbols[0] - 1
        pilot_rx = received[first:last:2, symbol, :]
        unused_rx = received[first + 1 : last : 2, symbol, :]
        pilot_scale = math.sqrt(2 ** (config.dmrs.cdm_groups_without_data - 1))
        pilot_ls = (torch.conj(reference[:, 0, None]) * pilot_rx / pilot_scale).T
        residual = pilot_ls - estimate[:, 0, first:last:2]

        # A strongly frequency-selective channel needs a shorter residual
        # smoother than a flat channel.  Use the reconstructed channel, not
        # the noisy pilots, to measure variation over four PRBs.  Select on
        # the device so this path remains CUDA-graph safe.
        if config.allocation.rb_size > 64:
            channel = estimate[:, 0, first:last]
            lag = 48
            channel_power = torch.mean(torch.abs(channel) ** 2)
            selectivity = torch.mean(
                torch.abs(channel[:, lag:] - channel[:, :-lag]) ** 2
            ) / channel_power.clamp(min=torch.finfo(self.real_dtype).tiny)
            short_window = selectivity > 0.25
            smooth = torch.where(
                short_window,
                self._smooth_pilot_residual(residual, 17),
                self._smooth_pilot_residual(residual, 25),
            )
        else:
            short_window = torch.zeros((), dtype=torch.bool, device=self.device)
            smooth = self._smooth_pilot_residual(residual, 25)

        noise_power = torch.mean(torch.abs(unused_rx) ** 2)
        pilot_power = torch.mean(torch.abs(pilot_rx) ** 2)
        tiny = torch.finfo(self.real_dtype).tiny
        measured_snr_db = 10 * torch.log10(
            (pilot_power - noise_power).clamp(min=tiny) / noise_power.clamp(min=tiny)
        )
        high_snr_weight = ((measured_snr_db - 10) / 10).clamp(0, 1)
        smooth_power = torch.mean(torch.abs(smooth) ** 2)
        noise_after_smoothing = torch.where(
            short_window,
            noise_power / (pilot_scale**2 * 17),
            noise_power / (pilot_scale**2 * 25),
        )
        excess_weight = (
            1 - noise_after_smoothing / smooth_power.clamp(min=tiny)
        ).clamp(0, 1)
        weight = high_snr_weight * excess_weight

        correction = torch.empty_like(estimate[:, 0, first:last])
        correction[:, ::2] = smooth
        correction[:, 1:-1:2] = (smooth[:, :-1] + smooth[:, 1:]) / 2
        correction[:, -1] = smooth[:, -1]
        estimate[:, 0, first:last] += weight * correction
        return estimate

    def _refine_two_layer_high_snr(
        self,
        estimate: torch.Tensor,
        received: torch.Tensor,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        """Remove smooth two-layer reconstruction bias from fOCC pilots."""

        config = self.config
        first = 12 * (config.allocation.start_prb_one_based - 1)
        n_sc = 12 * config.allocation.rb_size
        last = first + n_sc
        symbol = config.dmrs.symbols[0] - 1
        pilot_rx = received[first:last:2, symbol, :]
        unused_rx = received[first + 1 : last : 2, symbol, :]
        pilot_scale = math.sqrt(2 ** (config.dmrs.cdm_groups_without_data - 1))
        pilot_ls = (torch.conj(reference[:, 0, None]) * pilot_rx / pilot_scale).T
        focc_sign = torch.ones(
            pilot_ls.shape[-1], dtype=self.real_dtype, device=self.device
        )
        focc_sign[1::2] = -1
        predicted = (
            estimate[:, 0, first:last:2]
            + focc_sign[None, :] * estimate[:, 1, first:last:2]
        )
        residual = pilot_ls - predicted
        paired = torch.stack(
            (
                (residual[:, 0::2] + residual[:, 1::2]) / 2,
                (residual[:, 0::2] - residual[:, 1::2]) / 2,
            ),
            dim=1,
        )

        window = 9
        smooth = self._smooth_pilot_residual(paired, window)
        noise_power = torch.mean(torch.abs(unused_rx) ** 2)
        pilot_power = torch.mean(torch.abs(pilot_rx) ** 2)
        tiny = torch.finfo(self.real_dtype).tiny
        measured_snr_db = 10 * torch.log10(
            (pilot_power - noise_power).clamp(min=tiny) / noise_power.clamp(min=tiny)
        )
        high_snr_weight = ((measured_snr_db - 10) / 10).clamp(0, 1)
        smooth_power = torch.mean(torch.abs(smooth) ** 2, dim=(0, 2))
        noise_after_smoothing = noise_power / (pilot_scale**2 * 2 * window)
        excess_weight = (
            1 - noise_after_smoothing / smooth_power.clamp(min=tiny)
        ).clamp(0, 1)
        weight = high_snr_weight * excess_weight

        pair_position = (
            torch.arange(n_sc, dtype=self.real_dtype, device=self.device) - 1
        ) / 4
        left = torch.floor(pair_position).to(torch.int64).clamp(0, smooth.shape[-1] - 1)
        right = (left + 1).clamp(max=smooth.shape[-1] - 1)
        fraction = (pair_position - left).clamp(0, 1)
        correction = (
            smooth.index_select(-1, left) * (1 - fraction)
            + smooth.index_select(-1, right) * fraction
        )
        estimate[:, :, first:last] += correction * weight[None, :, None]
        return estimate

    def _project_dmrs_grid_groups(
        self,
        config,
        received,
        reference,
        grid_indices,
        ports,
        n_rx,
        n_dmrs_sc,
        projection,
        total_noise,
    ):
        """Accumulate the existing grid projections and noise in their original order."""
        for grid in range(2):
            layers = [
                layer
                for layer, grid_index in enumerate(grid_indices)
                if grid_index == grid
            ]
            if not layers:
                if config.dmrs.cdm_groups_without_data == 2:
                    total_noise += torch.sum(torch.abs(received[grid::2]) ** 2)
                continue
            grid_received = received[grid::2]
            removed = torch.conj(reference[:, 0])[:, None] * grid_received
            focc_layers = {ports[layer] & 1: layer for layer in layers}
            noise_workspace = torch.zeros(
                (n_rx, self.n_zp),
                dtype=self.complex_dtype,
                device=self.device,
            )
            noise_workspace[:, :n_dmrs_sc] = (removed * self.hamming_window[:, None]).T
            noise_workspace = (
                torch.fft.ifft(noise_workspace, n=self.n_zp, dim=1) * self.n_zp
            )
            for focc in focc_layers:
                total_noise += torch.sum(
                    torch.abs(noise_workspace[:, self.noise_indices[focc]]) ** 2
                )

            workspace = torch.zeros(
                (3, n_rx, self.n_zp),
                dtype=self.complex_dtype,
                device=self.device,
            )
            workspace[:, :, :n_dmrs_sc] = (
                torch.conj(self.eigenvectors)[:, None, :] * removed.T[None]
            )
            workspace = torch.fft.ifft(workspace, n=self.n_zp, dim=2) * self.n_zp
            for focc, layer in focc_layers.items():
                projection[:, :, layer] = workspace[:, :, self.signal_indices[focc]]
        return total_noise

    def _run_wide_allocation(self, receive_grid, values, reference, config):
        """Run the existing wide-allocation block and seam reconstruction."""
        if self.batch_windows:
            return self._run_window_batch(values, reference)
        full = torch.zeros(
            (
                config.channel.output_antennas,
                config.allocation.layers,
                config.carrier.subcarriers,
            ),
            dtype=self.complex_dtype,
            device=self.device,
        )
        allocation_start = 12 * (config.allocation.start_prb_one_based - 1)
        last_block_estimator: PuschRkhsEstimator | None = None
        last_block_output: torch.Tensor | None = None
        for input_prb, output_prb, output_count, estimator in self._blocks:
            block = estimator.run(
                receive_grid,
                reference[6 * input_prb : 6 * (input_prb + 64)],
            )
            last_block_estimator = estimator
            last_block_output = block
            first = allocation_start + 12 * output_prb
            last = first + 12 * output_count
            full[:, :, first:last] = block[:, :, first:last]
        seam_radius_prb = 32
        for (seam_prb, input_prb, estimator), weight in zip(
            self._seam_blocks, self._seam_weights, strict=True
        ):
            if estimator is last_block_estimator:
                assert last_block_output is not None
                block = last_block_output
            else:
                block = estimator.run(
                    receive_grid,
                    reference[6 * input_prb : 6 * (input_prb + 64)],
                )
            low_prb = max(0, seam_prb - seam_radius_prb)
            high_prb = min(seam_prb + seam_radius_prb, config.allocation.rb_size)
            first = allocation_start + 12 * low_prb
            last = allocation_start + 12 * high_prb
            full[:, :, first:last] = (
                full[:, :, first:last] * (1 - weight) + block[:, :, first:last] * weight
            )
        if (
            config.allocation.layers == 1
            and config.dmrs.cdm_groups_without_data == 2
            and config.dmrs.port_indices == (1,)
        ):
            full = self._refine_single_layer_high_snr(full, values, reference)
        elif (
            config.allocation.layers == 2
            and config.dmrs.cdm_groups_without_data == 2
            and config.dmrs.port_indices == (1, 2)
        ):
            full = self._refine_two_layer_high_snr(full, values, reference)
        return full

    def run(
        self, receive_grid: torch.Tensor, dmrs_sequence: torch.Tensor
    ) -> torch.Tensor:
        config = self.config
        values = receive_grid.to(device=self.device, dtype=self.complex_dtype)
        reference = dmrs_sequence.to(device=self.device, dtype=self.complex_dtype)
        if reference.ndim == 1:
            reference = reference[:, None]
        if self._blocks:
            return self._run_wide_allocation(receive_grid, values, reference, config)
        n_prb = config.allocation.rb_size
        n_sc = n_prb * 12
        n_dmrs_sc = n_prb * 6
        n_rx = config.channel.output_antennas
        n_layers = config.allocation.layers
        start_sc = 12 * (config.allocation.start_prb_one_based - 1)
        dmrs_symbol = config.dmrs.symbols[0] - 1
        received = values[start_sc : start_sc + n_sc, dmrs_symbol, :]

        ports = tuple(port - 1 for port in config.dmrs.port_indices)
        grid_indices = tuple((port & 2) >> 1 for port in ports)
        projection = torch.zeros(
            (3, n_rx, n_layers, self.n_cp),
            dtype=self.complex_dtype,
            device=self.device,
        )
        total_noise = torch.zeros((), dtype=self.real_dtype, device=self.device)
        rolloff = max(math.floor((self.n_zp / 2 - self.n_cp) / 4), 3)
        noise_count = n_layers * (self.n_zp / 2 - self.n_cp - 2 * rolloff) * n_rx
        total_noise = self._project_dmrs_grid_groups(
            config,
            received,
            reference,
            grid_indices,
            ports,
            n_rx,
            n_dmrs_sc,
            projection,
            total_noise,
        )

        noise = total_noise / ((0.3974 * n_dmrs_sc + 0.0032) * noise_count)
        flat_two_layer = torch.zeros((), dtype=torch.bool, device=self.device)
        if (
            # A 32-PRB block supplies 96 independent fOCC pilot pairs.
            n_prb >= 32
            and n_layers == 2
            and config.dmrs.cdm_groups_without_data == 2
            and config.dmrs.port_indices == (1, 2)
        ):
            flat_two_layer = self._flat_two_layer_pilots(received, reference)
        residual = projection.clone()
        interval_indices = torch.zeros(self.n_cp, dtype=torch.int64, device=self.device)
        coefficients = torch.zeros_like(projection)
        selected_intervals = torch.zeros(
            self.n_cp, dtype=torch.bool, device=self.device
        )
        active = torch.ones((), dtype=torch.bool, device=self.device)
        eigenvalues = self.eigenvalues[:, None, None, None]
        selection_threshold = 3.0 * noise * n_layers * n_rx
        eig = self.eigenvalues[:, None, None]
        for interval_count in range(self.n_cp):
            weighted_power = eigenvalues * torch.abs(residual) ** 2
            psd = torch.sum(weighted_power, dim=0)
            psd = torch.clamp(
                psd / (n_dmrs_sc * self.sum_eigenvalues) - noise / n_dmrs_sc,
                min=0,
            )
            correlation = (
                torch.sum(weighted_power, dim=(0, 1, 2)) / self.sum_eigenvalues
            )
            correlation = torch.where(
                selected_intervals, torch.zeros_like(correlation), correlation
            )
            update = torch.argmax(correlation)
            peak = torch.gather(correlation, 0, update.reshape(1)).squeeze(0)
            # Once independent pilot pairs establish a flat channel, later
            # delay terms fit residual noise rather than physical multipath.
            accepted = (
                active
                & (peak > selection_threshold)
                & ((interval_count == 0) | ~flat_two_layer)
            )
            active = accepted
            if self.device.type == "cpu" and not bool(accepted):
                # The remaining coefficients stay zero.  Keep the GPU loop
                # fixed-length to avoid a per-interval host synchronization.
                break
            local = torch.index_select(residual, -1, update.reshape(1)).squeeze(-1)
            power = torch.index_select(psd, -1, update.reshape(1)).squeeze(-1)[None]
            coefficient = eig * power / (eig * power + noise) * local
            coefficient = coefficient * accepted.to(coefficient.dtype)
            interval_indices[interval_count].copy_(update)
            coefficients[..., interval_count].copy_(coefficient)
            selected_intervals = selected_intervals | (
                torch.nn.functional.one_hot(update, num_classes=self.n_cp).to(
                    torch.bool
                )
                & accepted
            )
            covariance = self.covariance_by_interval.index_select(
                0, update.reshape(1)
            ).squeeze(0)
            residual -= torch.einsum("abi,bAL->aALi", covariance, coefficient)

        estimate = self._interpolate(
            coefficients=coefficients,
            interval_indices=interval_indices,
            grid_indices=grid_indices,
        )
        estimate /= math.sqrt(2 ** (config.dmrs.cdm_groups_without_data - 1))
        full = torch.zeros(
            (n_rx, n_layers, config.carrier.subcarriers),
            dtype=self.complex_dtype,
            device=self.device,
        )
        full[:, :, start_sc : start_sc + n_sc] = estimate.permute(1, 0, 2)
        return full


__all__ = [
    "PuschRkhsEstimator",
    "PuschRkhsTables",
    "RkhsFftParameters",
    "RkhsPrbParameters",
    "derive_pusch_rkhs_tables",
]

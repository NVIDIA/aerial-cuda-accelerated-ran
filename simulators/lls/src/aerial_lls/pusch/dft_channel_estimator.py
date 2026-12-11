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

"""DFT interpolation of type-1 PUSCH DMRS channel estimates."""

from __future__ import annotations

import math

import numpy as np
import torch

from .config import PuschCaseConfig


def _edge_weights(spacing: float, spread: float, upper: bool, occ: bool) -> np.ndarray:
    """Wiener extrapolation from four physical PRBs to one virtual PRB."""
    base = 2 * spacing * np.arange(24, dtype=np.float64)
    target = 2 * spacing * (np.arange(24, 30) if upper else np.arange(-6, 0))
    covariance = np.sinc(spread * (base[:, None] - base[None, :]))
    cross = np.sinc(spread * (target[:, None] - base[None, :]))
    if occ:
        signs = (-1.0) ** np.arange(24)
        target_signs = (-1.0) ** (np.arange(24, 30) if upper else np.arange(-6, 0))
        covariance *= 1 + signs[:, None] * signs[None, :]
        cross *= 1 + target_signs[:, None] * signs[None, :]
    return cross @ np.linalg.pinv(covariance + 1e-3 * np.eye(24))


class PuschDftEstimator:
    """Prepared DFT estimator for a single DMRS position."""

    def __init__(self, config: PuschCaseConfig, device: torch.device) -> None:
        if config.dmrs.configuration_type != 0:
            raise NotImplementedError("DFT channel estimation requires type-1 DMRS")
        self.config = config
        self.device = device
        self.ports = tuple(port - 1 for port in config.dmrs.port_indices)
        self.grids = tuple(sorted({(port & 2) >> 1 for port in self.ports}))
        self.symbols = torch.as_tensor(config.dmrs.symbols, device=device) - 1
        # Virtual extension needs four physical PRBs for each edge filter.
        self.use_virtual = (
            config.receiver.dft_use_virtual_prbs and config.allocation.rb_size >= 4
        )
        self.per_stream = config.receiver.dft_per_stream
        n_prb = config.allocation.rb_size
        dmrs_count = 6 * (n_prb + 2 * self.use_virtual)
        self.fft_size = max(64, 1 << (dmrs_count - 1).bit_length())
        if self.fft_size > 2048:
            raise ValueError("DFT estimator supports at most 2048 DMRS FFT points")
        self.cp = (288 * self.fft_size * 2) // 4096
        self.window_in = self._window(self.fft_size)
        self.window_out = self._window(2 * self.fft_size)
        self.edge_filters: dict[tuple[bool, bool], torch.Tensor] = {}
        if self.use_virtual:
            spacing = config.carrier.subcarrier_spacing_hz
            spread = config.receiver.dft_virtual_prb_delay_spread_seconds
            for upper in (False, True):
                for occ in (False, True):
                    self.edge_filters[upper, occ] = torch.as_tensor(
                        _edge_weights(spacing, spread, upper, occ),
                        dtype=torch.complex64,
                        device=device,
                    )

    def _window(self, size: int) -> torch.Tensor:
        index = torch.arange(size, device=self.device, dtype=torch.float32)
        return 0.54 + 0.46 * torch.cos(2 * torch.pi * index / size)

    def _extend(
        self, samples: torch.Tensor, delay: torch.Tensor, occ: bool
    ) -> torch.Tensor:
        if not self.use_virtual:
            return samples
        # Remove the common timing slope before extrapolation and restore it
        # on the synthesized tones. The slope is measured per DMRS grid.
        delay = delay.clamp(-288 / 4096, 288 / 4096)
        edge = torch.arange(24, device=self.device, dtype=torch.float32)
        phase = torch.exp(4j * torch.pi * delay * edge)
        lower_index = torch.arange(-6, 0, device=self.device, dtype=torch.float32)
        upper_index = torch.arange(24, 30, device=self.device, dtype=torch.float32)
        lower = self.edge_filters[False, occ] @ (samples[:24] * phase)
        upper = self.edge_filters[True, occ] @ (samples[-24:] * phase)
        lower *= torch.exp(-4j * torch.pi * delay * lower_index)
        upper *= torch.exp(-4j * torch.pi * delay * upper_index)
        return torch.cat((lower, samples, upper))

    def _build_dft_contexts(
        self,
        config: PuschCaseConfig,
        n_rx: int,
        ls: torch.Tensor,
        delay: torch.Tensor,
        size: int,
        tap_indices: torch.Tensor,
        half: int,
        cp_left: int,
        cp_right: int,
    ) -> list[
        tuple[
            int,
            list[int],
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]
    ]:
        """Preserve one bounded stage of the existing calculation."""
        contexts = []
        for grid_index, grid in enumerate(self.grids):
            for occ_time in range(config.dmrs.max_length):
                layers = [
                    i
                    for i, port in enumerate(self.ports)
                    if (port & 2) >> 1 == grid and (port & 4) >> 2 == occ_time
                ]
                if not layers:
                    continue
                occ_frequency = len(layers) > 1
                offset = torch.round(delay[occ_time, grid_index] * 2 * size).to(
                    torch.int64
                )
                offset = offset.clamp(-(cp_right - 1), cp_left - 1)
                b1 = (cp_right + offset) % size
                b4 = (-cp_left + offset) % size
                b2 = -cp_left + offset + size // 2
                b3 = b1 + size // 2
                taps = torch.zeros(
                    (size, n_rx), device=self.device, dtype=torch.complex64
                )
                noise = torch.zeros(n_rx, device=self.device)
                for rx in range(n_rx):
                    samples = self._extend(
                        ls[:, occ_time, grid_index, rx],
                        delay[occ_time, grid_index],
                        occ_frequency,
                    )
                    spectrum = torch.zeros(
                        size, device=self.device, dtype=torch.complex64
                    )
                    spectrum[:half] = samples[half:]
                    spectrum[-half:] = samples[:half]
                    time = torch.fft.ifft(spectrum * self.window_in)
                    power = time.abs().square()
                    noise_mask = (tap_indices >= b1) & (tap_indices <= b4)
                    if occ_frequency:
                        noise_mask = ((tap_indices >= b1) & (tap_indices <= b2)) | (
                            (tap_indices >= b3) & (tap_indices <= b4)
                        )
                    noise[rx] = (
                        power.masked_fill(~noise_mask, 0).sum() / noise_mask.sum()
                    )
                    taps[:, rx] = time.masked_fill(noise_mask, 0)
                contexts.append((grid, layers, b1, b2, b3, b4, taps, noise))
        return contexts

    def _write_dft_contexts(
        self,
        config: PuschCaseConfig,
        n_prb: int,
        n_rx: int,
        size: int,
        tap_indices: torch.Tensor,
        contexts: list[
            tuple[
                int,
                list[int],
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
            ]
        ],
        global_threshold: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        """Preserve one bounded stage of the existing calculation."""
        for grid, layers, b1, b2, b3, b4, taps, noise in contexts:
            gamma = taps.abs().square() / noise[None, :].clamp_min(1e-30)
            if self.per_stream:
                snr = taps.abs().square().mean(dim=0) / noise.clamp_min(1e-30)
                threshold = torch.where(snr < 10, 0.7, 0.0)[None, :]
                weighting = 1 - 1 / gamma.clamp_min(1e-10)
                taps *= torch.where(weighting > threshold, weighting, 0)
            else:
                weighting = 1 - 1 / gamma.mean(dim=1).clamp_min(1e-10)
                taps *= torch.where(weighting > global_threshold, weighting, 0)[:, None]
            for rx in range(n_rx):
                for local_layer, layer in enumerate(layers):
                    first_half = torch.zeros(
                        size, device=self.device, dtype=torch.complex64
                    )
                    second_half = torch.zeros(
                        size, device=self.device, dtype=torch.complex64
                    )
                    if local_layer == 0:
                        first_half = taps[:, rx].masked_fill(tap_indices >= b1 - 1, 0)
                        second_half = taps[:, rx].masked_fill(tap_indices < b4, 0)
                    else:
                        sign = (-1) ** (n_prb % 2)
                        shifted = torch.roll(taps[:, rx], shifts=-size // 2)
                        first_half = (sign * shifted).masked_fill(
                            tap_indices >= b1 - 1, 0
                        )
                        second_half = (sign * shifted).masked_fill(tap_indices < b4, 0)
                    padded = torch.cat((first_half, second_half))
                    interpolated = torch.fft.fft(padded) / (self.window_out + 1e-10)
                    count = 6 * (n_prb + 2 * self.use_virtual)
                    ordered = torch.cat((interpolated[-count:], interpolated[:count]))
                    edge = 12 if self.use_virtual else 0
                    read = edge - grid
                    start = 12 * (config.allocation.start_prb_one_based - 1)
                    indices = (
                        read + torch.arange(12 * n_prb, device=self.device)
                    ) % ordered.numel()
                    output[rx, layer, start : start + 12 * n_prb] = ordered[indices]

    def run(
        self, receive_grid: torch.Tensor, dmrs_sequence: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        config = self.config
        n_prb = config.allocation.rb_size
        n_layers = config.allocation.layers
        n_rx = receive_grid.shape[-1]
        reference = dmrs_sequence.to(device=self.device, dtype=torch.complex64)
        if reference.ndim == 1:
            reference = reference[:, None]
        if reference.shape != (6 * n_prb, config.dmrs.max_length):
            raise ValueError("DFT DMRS reference shape does not match allocation")
        tones = 12 * (config.allocation.start_prb_one_based - 1) + 2 * torch.arange(
            6 * n_prb, device=self.device
        )
        raw = torch.stack(
            [receive_grid[tones + grid][:, self.symbols, :] for grid in self.grids],
            dim=2,
        ).to(torch.complex64)
        despread = raw * reference.conj()[:, :, None, None] / math.sqrt(2)
        ls = torch.zeros(
            (6 * n_prb, config.dmrs.max_length, len(self.grids), n_rx),
            device=self.device,
            dtype=torch.complex64,
        )
        for grid_index in range(len(self.grids)):
            if config.dmrs.max_length == 1:
                ls[:, 0, grid_index] = despread[:, 0, grid_index]
            else:
                ls[:, 0, grid_index] = despread[:, :, grid_index].mean(dim=1)
                ls[:, 1, grid_index] = (
                    despread[:, 0, grid_index] - despread[:, 1, grid_index]
                ) / 2
        sparse = torch.zeros(
            (config.carrier.subcarriers, n_layers, n_rx),
            device=self.device,
            dtype=torch.complex64,
        )
        for layer, port in enumerate(self.ports):
            local = ls[:, (port & 4) >> 2, self.grids.index((port & 2) >> 1)]
            if port & 1:
                local = (
                    local
                    * ((-1.0) ** torch.arange(6 * n_prb, device=self.device))[:, None]
                )
            sparse[tones + ((port & 2) >> 1), layer] = local
        # The two-tone correlation measures the common frequency slope.
        stop = 3 * n_prb - 1
        corr = (
            ls[:stop].conj() * ls[2 : stop + 2]
            + ls[1 : stop + 1].conj() * ls[3 : stop + 3]
        ).sum(dim=(0, 3))
        delay = -torch.angle(corr) / (8 * torch.pi)
        output = torch.zeros(
            (n_rx, n_layers, config.carrier.subcarriers),
            device=self.device,
            dtype=torch.complex64,
        )
        size = self.fft_size
        tap_indices = torch.arange(size, device=self.device)
        half = 3 * (n_prb + 2 * self.use_virtual)
        cp_left = math.floor(self.cp * 0.75)
        cp_right = math.floor(self.cp * 1.25)
        contexts = self._build_dft_contexts(
            config, n_rx, ls, delay, size, tap_indices, half, cp_left, cp_right
        )
        all_taps = torch.stack([item[6] for item in contexts])
        all_noise = torch.stack([item[7] for item in contexts])
        global_snr = all_taps.abs().square().mean() / all_noise.mean().clamp_min(1e-30)
        global_threshold = torch.where(global_snr < 10, 0.7, 0.0)
        self._write_dft_contexts(
            config, n_prb, n_rx, size, tap_indices, contexts, global_threshold, output
        )
        if config.dmrs.cdm_groups_without_data == 1:
            output *= math.sqrt(2)
        return output, sparse, delay, ls

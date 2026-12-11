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

"""Canonical 4..256-port SRS DFT estimator with delay and spatial-angle tap selection.

The processing order follows the reference SRS DFT path: remove the SRS
sequence, window and transform frequency to delay, select CP taps, transform
the physical antenna panels to angle, then reconstruct each cyclic-shift port.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, overload

import numpy as np
import torch

from aerial_lls.common.antenna_arrays import BS_PANEL_PORTS, canonical_bs_panel

type DftSrsEstimate = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
type DftSrsEstimateWithMean = tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]


@dataclass(frozen=True, slots=True)
class DftSrsGroup:
    """Static receive geometry and device reference for one SRS group."""

    ue_ports: tuple[tuple[int, int, int, int, int], ...]
    frequency_indices: torch.Tensor
    symbols: tuple[int, ...]
    reference: torch.Tensor
    n_sc: int
    n_fft: int
    comb: int
    prg: int
    n_prbs: int
    hop_start: int


def prepare_dft_srs_group(
    users: list[object],
    group: object,
    table: object,
    received: torch.Tensor,
) -> DftSrsGroup:
    """Resolve host descriptors before entering a CUDA graph capture."""

    ue = int(group.ueIdxs[0])
    desc = users[ue]
    hop = int(group.ueHopIdxs[0])
    comb_index = int(group.ueCombIdxs[0])
    comb = int(desc.combSize)
    n_prbs = int(desc.nPrbsPerHop)
    n_sc = n_prbs * int(desc.nCombScPerPrb)
    if received.ndim != 3 or received.shape[2] not in BS_PANEL_PORTS:
        raise ValueError("SRS DFT requires a canonical 4..256-port received grid")
    if comb not in (2, 4) or n_sc < 12:
        raise ValueError("SRS DFT requires comb 2 or 4 and at least 12 sounding REs")
    n_fft = 3 * 2 ** (math.ceil(math.log2(n_sc)) - 1)
    if n_fft < n_sc:
        raise ValueError("SRS DFT transform is smaller than the sounding allocation")
    hop_start = int(desc.hopStartPrbs[hop])
    subcarrier = np.arange(n_sc)
    frequency = 12 * hop_start + subcarrier * comb + int(desc.combOffsets[comb_index])
    if frequency[0] < 0 or frequency[-1] >= received.shape[0]:
        raise ValueError("SRS DFT hop extends beyond the received grid")
    repetitions = int(desc.nRepPerHop[hop])
    symbols = tuple(int(value) for value in desc.repSymIdxs[:repetitions, hop])
    phase_rows = []
    for symbol in symbols:
        relative = symbol - int(desc.repSymIdxs[0, 0])
        if int(desc.lowPaprTableIdx) in (0, 1):
            source = (
                table.srsLowPaprTable0
                if int(desc.lowPaprTableIdx) == 0
                else table.srsLowPaprTable1
            )
            phase = np.pi * np.asarray(source)[int(desc.u[relative]), :n_sc] / 4
        else:
            prime = int(desc.lowPaprPrime)
            modulus = subcarrier % prime
            phase = -np.pi * int(desc.q[relative]) * modulus * (modulus + 1) / prime
        phase_rows.append(phase + float(desc.alphaCommon) * subcarrier)
    reference = torch.as_tensor(
        np.exp(-1j * np.stack(phase_rows)),
        dtype=received.dtype,
        device=received.device,
    )
    ports = []
    n_reported = int(group.nUes)
    for ue, comb_index, hop in zip(
        group.ueIdxs[:n_reported],
        group.ueCombIdxs[:n_reported],
        group.ueHopIdxs[:n_reported],
        strict=True,
    ):
        current = users[ue]
        if int(current.prgSize) != int(desc.prgSize):
            raise ValueError("SRS DFT group has inconsistent PRG size")
        for port in range(int(current.nPortsPerComb)):
            # Transmitted SRS uses a phase advance, which the inverse FFT
            # places at the negative cyclic-shift delay bin.
            shift = -int(current.portToFoccMap[port, comb_index]) % int(
                current.n_SRS_cs_max
            )
            ports.append(
                (
                    int(ue),
                    int(comb_index),
                    int(hop),
                    int(port),
                    shift,
                )
            )
    return DftSrsGroup(
        tuple(ports),
        torch.as_tensor(frequency, dtype=torch.long, device=received.device),
        symbols,
        reference,
        n_sc,
        n_fft,
        comb,
        int(desc.prgSize),
        n_prbs,
        hop_start,
    )


def _dft_port_spacing(
    plan: DftSrsGroup,
    n_ports: int,
    n_fft: int,
) -> tuple[int, float]:
    """Preserve one bounded stage of the existing calculation."""
    if plan.comb == 4:
        divisor = _dft_comb4_divisor(n_ports)
        spacing = n_fft // divisor
        shift_unit = n_fft / 12
    else:
        divisor = _dft_comb2_divisor(n_ports)
        spacing = n_fft // divisor
        shift_unit = n_fft / 8
    return spacing, shift_unit


def _dft_comb4_divisor(
    n_ports: int,
) -> int:
    """Keep the authored port-count divisor selection."""
    divisor = (
        1
        if n_ports == 1
        else 2
        if n_ports == 2
        else 4
        if n_ports <= 4
        else 6
        if n_ports <= 6
        else 12
    )
    return divisor


def _dft_comb2_divisor(
    n_ports: int,
) -> int:
    """Keep the authored port-count divisor selection."""
    divisor = 1 if n_ports == 1 else 2 if n_ports == 2 else 4 if n_ports <= 4 else 8
    return divisor


@overload
def estimate_dft_srs_group(
    received: torch.Tensor,
    plan: DftSrsGroup,
    polarization: int,
    *,
    report_prg_mean: Literal[False] = False,
) -> DftSrsEstimate: ...


@overload
def estimate_dft_srs_group(
    received: torch.Tensor,
    plan: DftSrsGroup,
    polarization: int,
    *,
    report_prg_mean: Literal[True],
) -> DftSrsEstimateWithMean: ...


@overload
def estimate_dft_srs_group(
    received: torch.Tensor,
    plan: DftSrsGroup,
    polarization: int,
    *,
    report_prg_mean: bool,
) -> DftSrsEstimate | DftSrsEstimateWithMean: ...


def estimate_dft_srs_group(
    received: torch.Tensor,
    plan: DftSrsGroup,
    polarization: int,
    *,
    report_prg_mean: bool = False,
) -> DftSrsEstimate | DftSrsEstimateWithMean:
    """Return center-tone channels, noise, power, and optional complex PRG means."""
    device = received.device
    real_dtype = received.real.dtype
    n_fft = plan.n_fft
    n_sc = plan.n_sc
    # The DFT reference flattens the panel as vertical, horizontal, polarization.
    n_vertical, n_horizontal = canonical_bs_panel(received.shape[2])
    panels = received.reshape(
        received.shape[0], received.shape[1], n_vertical, n_horizontal, 2
    )
    panels = panels.permute(0, 1, 4, 2, 3)
    rx = torch.zeros(
        (n_sc, n_vertical, n_horizontal), dtype=received.dtype, device=device
    )
    for index, symbol in enumerate(plan.symbols):
        rx = (
            rx
            + panels[plan.frequency_indices, symbol, polarization]
            * plan.reference[index, :, None, None]
        )
    rx = rx / len(plan.symbols)

    freq_window = torch.kaiser_window(
        n_fft,
        periodic=False,
        beta=2,
        dtype=real_dtype,
        device=device,
    )
    freq_window = freq_window / torch.sqrt(freq_window.square().mean())
    start = (n_fft - n_sc) // 2
    padded = torch.zeros(
        (n_fft, n_vertical, n_horizontal), dtype=received.dtype, device=device
    )
    padded[start : start + n_sc] = rx
    delay = torch.fft.ifft(padded * freq_window[:, None, None], dim=0, norm="ortho")

    n_ports = len(plan.ue_ports)
    spacing, shift_unit = _dft_port_spacing(plan, n_ports, n_fft)
    noise_bins = torch.arange(-160, -149, device=device)
    noise = torch.zeros((), dtype=real_dtype, device=device)
    for port in range(n_ports):
        index = torch.remainder(noise_bins + (port + 1) * spacing, n_fft)
        noise = noise + delay[index].abs().square().mean()
    noise = noise / n_ports
    tiny = torch.finfo(real_dtype).tiny
    noise = noise.clamp_min(tiny)
    noise_frequency = (
        noise / freq_window[start : start + n_sc].square().mean() * n_fft / n_sc
    )

    cp_bins = int(n_fft * 2.33e-6 * plan.comb * 30e3)
    tap_count = max(1, min(cp_bins, int(spacing * 0.9)))
    relative = torch.arange(-20, tap_count - 20, device=device)
    weight = 1 - noise / delay.abs().square().mean(dim=(1, 2)).clamp_min(tiny)
    keep = torch.zeros(n_fft, dtype=torch.int32, device=device)
    for _ue, _comb, _hop, _port, shift in plan.ue_ports:
        positions = torch.remainder(relative + round(shift * shift_unit), n_fft)
        keep.index_add_(0, positions, (weight[positions] > 0.3).to(torch.int32))
    delay = delay * (keep > 0)[:, None, None]

    spatial_vertical, spatial_horizontal = 2 * n_vertical, 2 * n_horizontal
    vertical_start = (spatial_vertical - n_vertical) // 2
    horizontal_start = (spatial_horizontal - n_horizontal) // 2
    vertical_slice = slice(vertical_start, vertical_start + n_vertical)
    horizontal_slice = slice(horizontal_start, horizontal_start + n_horizontal)
    ant_window = torch.hamming_window(
        spatial_vertical, periodic=False, dtype=real_dtype, device=device
    )[:, None]
    ant_window = (
        ant_window
        * torch.hamming_window(
            spatial_horizontal, periodic=False, dtype=real_dtype, device=device
        )[None, :]
    )
    ant_window = ant_window / torch.sqrt(ant_window.square().mean())
    spatial = torch.zeros(
        (n_fft, spatial_vertical, spatial_horizontal),
        dtype=received.dtype,
        device=device,
    )
    spatial[:, vertical_slice, horizontal_slice] = delay
    spatial = torch.fft.ifftn(spatial * ant_window[None], dim=(1, 2), norm="ortho")
    spatial = torch.where(
        spatial.abs().square() >= 2 * noise_frequency,
        spatial,
        torch.zeros_like(spatial),
    )

    prg_count = plan.n_prbs // plan.prg
    per_prg = plan.prg * 12 // plan.comb
    sample_indices = torch.arange(prg_count, device=device) * per_prg + per_prg // 2
    estimates = []
    powers = []
    physical = []
    for _ue, _comb, _hop, _port, shift in plan.ue_ports:
        retained = torch.arange(-20, spacing - 20, device=device)
        source = torch.remainder(retained + round(shift * shift_unit), n_fft)
        target = torch.remainder(retained, n_fft)
        isolated = torch.zeros_like(spatial)
        isolated[target] = spatial[source]
        frequency = torch.fft.fftn(isolated, dim=(0, 1, 2), norm="ortho")
        frequency = frequency / ant_window[None]
        frequency = frequency[:, vertical_slice, horizontal_slice]
        frequency = (
            frequency[start : start + n_sc]
            / freq_window[start : start + n_sc, None, None]
        )
        if report_prg_mean:
            physical.append(frequency.reshape(prg_count, per_prg, -1).mean(dim=1))
        samples = frequency[sample_indices].reshape(
            prg_count, n_vertical * n_horizontal
        )
        estimates.append(samples)
        powers.append(samples.abs().square().mean())
    if report_prg_mean:
        return (
            torch.stack(estimates),
            noise_frequency,
            torch.stack(powers),
            torch.stack(physical),
        )
    return torch.stack(estimates), noise_frequency, torch.stack(powers)


__all__ = ["DftSrsGroup", "prepare_dft_srs_group", "estimate_dft_srs_group"]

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

"""Exact equivalence gates for replacing the translated DL OFDM loops."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

import aerial_lls.sim.slots.downlink_transmitter as downlink_transmitter
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.sim.slots.downlink_ofdm import (
    demodulate_downlink_samples,
    downlink_cp_lengths,
    modulate_downlink_grid,
)


def _carrier(mu: int, slot: int, *, fft_size: int = 256):
    sampling_rate = 15_000 * 2**mu * fft_size
    cp_long = round((144 * 2 ** (-mu) + 16) / 2048 * fft_size)
    cp_short = round(144 * 2 ** (-mu) / 2048 * fft_size)
    samples = sum(
        fft_size
        + (cp_long if slot * 14 + symbol + 1 in (1, 1 + 7 * 2**mu) else cp_short)
        for symbol in range(14)
    )
    return struct(
        mu=mu,
        idxSlot=slot,
        Nfft=fft_size,
        N_sc=144,
        N_symb_slot=14,
        N_samp_slot=samples,
        T_c=1 / (480e3 * 4096),
        T_samp=1 / sampling_rate,
    )


def _legacy_modulate(grid: torch.Tensor, carrier) -> torch.Tensor:
    cp_long, cp_short = downlink_cp_lengths(carrier)
    antenna_slots = []
    for antenna in range(grid.shape[2]):
        symbols = []
        for symbol in range(carrier.N_symb_slot):
            index = carrier.idxSlot * carrier.N_symb_slot + symbol + 1
            frequency = grid[:, symbol, antenna]
            fft_input = torch.zeros(carrier.Nfft, dtype=grid.dtype, device=grid.device)
            half = carrier.N_sc // 2
            fft_input[:half] = frequency[half:]
            fft_input[-half:] = frequency[:half]
            time = torch.fft.ifft(fft_input) * math.sqrt(carrier.Nfft)
            cp = cp_long if index in (1, 1 + 7 * 2**carrier.mu) else cp_short
            symbols.append(torch.cat((time[-cp:], time)))
        antenna_slots.append(torch.cat(symbols)[: int(carrier.N_samp_slot)])
    return torch.stack(antenna_slots, dim=1)


def _legacy_demodulate(samples: torch.Tensor, carrier) -> torch.Tensor:
    cp_long, cp_short = downlink_cp_lengths(carrier)
    grid = torch.zeros(
        (carrier.N_sc, carrier.N_symb_slot, samples.shape[1]),
        dtype=samples.dtype,
        device=samples.device,
    )
    for antenna in range(samples.shape[1]):
        start = 0
        for symbol in range(carrier.N_symb_slot):
            index = carrier.idxSlot * carrier.N_symb_slot + symbol + 1
            cp = cp_long if index in (1, 1 + 7 * 2**carrier.mu) else cp_short
            time = samples[start + cp : start + cp + carrier.Nfft, antenna]
            frequency = torch.fft.fft(time, carrier.Nfft) / math.sqrt(carrier.Nfft)
            half = carrier.N_sc // 2
            grid[:half, symbol, antenna] = frequency[-half:]
            grid[half:, symbol, antenna] = frequency[:half]
            start += cp + carrier.Nfft
    return grid


@pytest.mark.parametrize(
    ("mu", "slot", "antennas", "dtype"),
    (
        (0, 0, 1, torch.complex64),
        (0, 0, 3, torch.complex128),
        (1, 0, 2, torch.complex128),
        (1, 1, 4, torch.complex64),
    ),
)
def test_common_ofdm_is_exact_for_dl_carrier_boundaries(
    mu: int,
    slot: int,
    antennas: int,
    dtype: torch.dtype,
) -> None:
    carrier = _carrier(mu, slot)
    generator = torch.Generator().manual_seed(20260824 + 10 * mu + slot)
    real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
    grid = torch.complex(
        torch.randn((144, 14, antennas), generator=generator, dtype=real_dtype),
        torch.randn((144, 14, antennas), generator=generator, dtype=real_dtype),
    )

    legacy_waveform = _legacy_modulate(grid, carrier)
    common_waveform = modulate_downlink_grid(grid, carrier)
    assert torch.equal(common_waveform, legacy_waveform)

    legacy_grid = _legacy_demodulate(legacy_waveform, carrier)
    common_grid = demodulate_downlink_samples(legacy_waveform, carrier)
    assert torch.equal(common_grid, legacy_grid)


def _transmitter_phy(grid: torch.Tensor, *, active_antennas: int):
    return SimpleNamespace(
        Config=SimpleNamespace(
            carrier=SimpleNamespace(
                numTxAnt=16,
                numTxPort=active_antennas,
                mu=1,
                idxSubframe=0,
                idxSlot=0,
            ),
            SimCtrl=SimpleNamespace(enable_dynamic_BF=0),
        ),
        tx=SimpleNamespace(Xtf=grid, Xt_frame=[]),
    )


def test_dl_ofdm_uses_only_matlab_active_antenna_inventory(monkeypatch) -> None:
    grid = torch.zeros((24, 14, 32), dtype=torch.complex128)
    phy = _transmitter_phy(grid, active_antennas=4)
    observed: list[torch.Tensor] = []

    def fake_modulate(value: torch.Tensor, _carrier) -> torch.Tensor:
        observed.append(value)
        return torch.zeros((40, value.shape[2]), dtype=value.dtype)

    monkeypatch.setattr(downlink_transmitter, "modulate_downlink_grid", fake_modulate)
    downlink_transmitter.gNbDlGenTimeDomainSig(phy)

    assert observed[0].shape == (24, 14, 4)
    assert phy.tx.Xtf.shape == (24, 14, 32)
    assert phy.tx.Xt.shape == (40, 4)


def test_dl_ofdm_rejects_missing_active_antenna_planes() -> None:
    phy = _transmitter_phy(
        torch.zeros((24, 14, 3), dtype=torch.complex128),
        active_antennas=4,
    )

    with pytest.raises(ValueError, match=r"grid has 3, carrier requires 4"):
        downlink_transmitter.gNbDlGenTimeDomainSig(phy)

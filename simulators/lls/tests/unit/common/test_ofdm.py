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

"""Shared OFDM batching equivalence tests."""

from __future__ import annotations

import math

import torch

from aerial_lls.common import ofdm_demodulate, ofdm_modulate


def _scalar_modulate(
    grid: torch.Tensor,
    *,
    fft_size: int,
    cp_long: int,
    cp_short: int,
    numerology: int,
    slot_index: int,
    samples_per_slot: int,
) -> torch.Tensor:
    subcarriers, symbols, antennas = grid.shape
    antenna_slots = []
    for antenna in range(antennas):
        parts = []
        for symbol in range(symbols):
            symbol_in_subframe = slot_index * symbols + symbol + 1
            frequency = grid[:, symbol, antenna]
            fft_input = torch.zeros(fft_size, dtype=grid.dtype)
            fft_input[: subcarriers // 2] = frequency[subcarriers // 2 :]
            fft_input[-subcarriers // 2 :] = frequency[: subcarriers // 2]
            time = torch.fft.ifft(fft_input) * math.sqrt(fft_size)
            cp = (
                cp_long
                if symbol_in_subframe in (1, 1 + 7 * 2**numerology)
                else cp_short
            )
            parts.append(torch.cat((time[-cp:], time)))
        antenna_slots.append(torch.cat(parts)[:samples_per_slot])
    return torch.stack(antenna_slots, dim=1)


def test_batched_ofdm_matches_scalar_antenna_order_and_roundtrips() -> None:
    generator = torch.Generator().manual_seed(34)
    grid = torch.complex(
        torch.randn((624, 14, 5), generator=generator),
        torch.randn((624, 14, 5), generator=generator),
    )
    parameters = dict(
        fft_size=1024,
        cp_long=80,
        cp_short=72,
        numerology=0,
        slot_index=0,
        samples_per_slot=15_360,
    )
    expected = _scalar_modulate(grid, **parameters)
    actual = ofdm_modulate(grid, **parameters, batched=True)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    recovered = ofdm_demodulate(
        actual,
        subcarriers=grid.shape[0],
        symbols_per_slot=grid.shape[1],
        batched=True,
        **{
            key: value for key, value in parameters.items() if key != "samples_per_slot"
        },
    )
    torch.testing.assert_close(recovered, grid, rtol=2e-6, atol=2e-6)

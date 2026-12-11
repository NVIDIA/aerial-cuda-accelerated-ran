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

"""Downlink carrier adapters for the channel-neutral OFDM implementation."""

from __future__ import annotations

from typing import Any

import torch

from aerial_lls.common import ofdm_demodulate, ofdm_modulate


def downlink_cp_lengths(carrier: Any) -> tuple[int, int]:
    cp_long = int(
        round(
            (144 * 2 ** (-int(carrier.mu)) + 16)
            * 64
            * float(carrier.T_c)
            / float(carrier.T_samp)
        )
    )
    cp_short = int(
        round(
            144
            * 2 ** (-int(carrier.mu))
            * 64
            * float(carrier.T_c)
            / float(carrier.T_samp)
        )
    )
    return cp_long, cp_short


def modulate_downlink_grid(
    grid: torch.Tensor,
    carrier: Any,
) -> torch.Tensor:
    cp_long, cp_short = downlink_cp_lengths(carrier)
    return ofdm_modulate(
        grid,
        fft_size=int(carrier.Nfft),
        cp_long=cp_long,
        cp_short=cp_short,
        numerology=int(carrier.mu),
        slot_index=int(carrier.idxSlot),
        samples_per_slot=int(carrier.N_samp_slot),
        batched=False,
    )


def demodulate_downlink_samples(
    samples: torch.Tensor,
    carrier: Any,
) -> torch.Tensor:
    cp_long, cp_short = downlink_cp_lengths(carrier)
    return ofdm_demodulate(
        samples,
        subcarriers=int(carrier.N_sc),
        symbols_per_slot=int(carrier.N_symb_slot),
        fft_size=int(carrier.Nfft),
        cp_long=cp_long,
        cp_short=cp_short,
        numerology=int(carrier.mu),
        slot_index=int(carrier.idxSlot),
        batched=False,
    )


__all__ = [
    "demodulate_downlink_samples",
    "downlink_cp_lengths",
    "modulate_downlink_grid",
]

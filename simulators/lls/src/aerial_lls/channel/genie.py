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

"""Build per-symbol genie CFRs without changing waveform filtering."""

from __future__ import annotations

import math

import numpy as np
import torch

from aerial_lls.runtime.numerical_policy import (
    active_dtype_policy,
    active_fidelity_mode,
    resolve_device,
)


def genieChannel(Chan, SimCtrl, currentTime, carrier):
    """Sample the configured channel at OFDM-symbol centers and return its CFR."""

    centers = _symbol_centers(carrier, SimCtrl)
    if active_fidelity_mode() == "fast" and resolve_device().type == "cuda":
        return _genie_channel_torch(
            Chan=Chan, current_time=currentTime, carrier=carrier, centers=centers
        )
    return _genie_channel_numpy(
        Chan=Chan, current_time=currentTime, carrier=carrier, centers=centers
    )


def _genie_channel_numpy(Chan, current_time, carrier, centers):
    per_symbol = getattr(Chan, "CDL_updateRateType", None) == "perSymbol"
    if getattr(Chan, "CDL2_runtimeModel", None) == "continuous-rays" and not per_symbol:
        times = float(current_time) + centers * float(Chan.T_samp)
        ray_initial = np.asarray(Chan.CDL2_rayInitialCoefficients)
        ray_doppler = np.asarray(Chan.CDL2_rayDopplerHz)
        phasors = np.exp(
            1j * 2.0 * np.pi * times[:, None, None] * ray_doppler[None, :, :]
        )
        path_gains = np.einsum("spr,prio->spio", phasors, ray_initial)
        symbol_firs = np.einsum(
            "lp,spio->iols", np.asarray(Chan.CDL2_pathFilters), path_gains
        )
    else:
        matrix = np.asarray(Chan.chanMatrix)
        absolute_start = int(round(float(current_time) / float(Chan.T_samp)))
        positions = (absolute_start + centers) / int(Chan.NbatchSamp)
        floors = np.floor(positions)
        lower = np.minimum(floors.astype(np.int64), matrix.shape[3] - 1)
        symbol_firs = matrix[..., lower]
    response = np.fft.fftshift(
        np.fft.fft(symbol_firs, n=int(carrier.Nfft), axis=2), axes=2
    )
    n_sc = int(carrier.N_sc)
    first = int(carrier.Nfft) // 2 - n_sc // 2
    result = np.transpose(response[:, :, first : first + n_sc, :], (2, 3, 1, 0))
    delay_samples = round(float(Chan.delay) / float(Chan.T_samp))
    subcarriers = np.arange(-n_sc // 2, n_sc // 2)
    delay_phase = np.exp(
        -1j * 2.0 * np.pi * delay_samples * subcarriers / int(carrier.Nfft)
    )
    return float(Chan.gain) * result * delay_phase[:, None, None, None]


def _genie_channel_torch(Chan, current_time, carrier, centers):
    device = resolve_device()
    policy = active_dtype_policy()
    center_tensor = torch.as_tensor(centers, dtype=policy.real, device=device)
    per_symbol = getattr(Chan, "CDL_updateRateType", None) == "perSymbol"
    if getattr(Chan, "CDL2_runtimeModel", None) == "continuous-rays" and not per_symbol:
        times = float(current_time) + center_tensor * float(Chan.T_samp)
        ray_initial = _channel_tensor(
            Chan=Chan,
            field_name="CDL2_rayInitialCoefficients",
            dtype=policy.complex,
            device=device,
        )
        ray_doppler = _channel_tensor(
            Chan=Chan, field_name="CDL2_rayDopplerHz", dtype=policy.real, device=device
        )
        path_filters = _channel_tensor(
            Chan=Chan,
            field_name="CDL2_pathFilters",
            dtype=policy.complex,
            device=device,
        )
        phasors = torch.exp(
            1j * 2.0 * torch.pi * times[:, None, None] * ray_doppler[None, :, :]
        ).to(policy.complex)
        path_gains = torch.einsum("spr,prio->spio", phasors, ray_initial)
        symbol_firs = torch.einsum("lp,spio->iols", path_filters, path_gains)
    else:
        matrix = _channel_tensor(
            Chan=Chan, field_name="chanMatrix", dtype=policy.complex, device=device
        )
        absolute_start = int(round(float(current_time) / float(Chan.T_samp)))
        positions = (absolute_start + center_tensor) / int(Chan.NbatchSamp)
        floors = torch.floor(positions)
        lower = torch.minimum(
            floors.to(torch.int64),
            torch.full_like(floors, int(matrix.shape[3]) - 1, dtype=torch.int64),
        )
        symbol_firs = matrix[..., lower]
    response = torch.fft.fftshift(
        torch.fft.fft(symbol_firs, n=int(carrier.Nfft), dim=2), dim=2
    )
    n_sc = int(carrier.N_sc)
    first = int(carrier.Nfft) // 2 - n_sc // 2
    result = response[:, :, first : first + n_sc, :].permute(2, 3, 1, 0)
    delay_samples = round(float(Chan.delay) / float(Chan.T_samp))
    subcarriers = torch.arange(-n_sc // 2, n_sc // 2, dtype=policy.real, device=device)
    delay_phase = torch.exp(
        -1j * 2.0 * torch.pi * delay_samples * subcarriers / int(carrier.Nfft)
    ).to(policy.complex)
    return float(Chan.gain) * result * delay_phase[:, None, None, None]


def _channel_tensor(Chan, field_name, dtype, device):
    tensor_name = f"{field_name}_torch"
    value = getattr(Chan, tensor_name, None)
    if (
        not isinstance(value, torch.Tensor)
        or value.device != device
        or value.dtype != dtype
    ):
        value = torch.as_tensor(getattr(Chan, field_name), dtype=dtype, device=device)
        setattr(Chan, tensor_name, value)
    return value


def _symbol_centers(carrier, SimCtrl):
    def matlab_round(value) -> int:
        return int(math.floor(float(value) + 0.5))

    kappa = 64
    cp0 = matlab_round(
        (144 * 2 ** (-int(carrier.mu)) + 16)
        * kappa
        * float(carrier.T_c)
        / float(carrier.T_samp)
    )
    cp1 = matlab_round(
        144
        * 2 ** (-int(carrier.mu))
        * kappa
        * float(carrier.T_c)
        / float(carrier.T_samp)
    )
    symbol_count = int(carrier.N_symb_slot)
    slot_in_subframe = (int(SimCtrl.global_idxSlot) - 1) % int(
        carrier.N_slot_subframe_mu
    )
    centers = []
    start = 0
    for symbol_index in range(symbol_count):
        symbol_in_subframe = slot_in_subframe * symbol_count + symbol_index + 1
        cp = cp0 if symbol_in_subframe in (1, 1 + 7 * 2 ** int(carrier.mu)) else cp1
        centers.append(start + cp + (int(carrier.Nfft) - 1) / 2.0)
        start += cp + int(carrier.Nfft)
    return np.asarray(centers, dtype=np.float64)


__all__ = ["genieChannel"]

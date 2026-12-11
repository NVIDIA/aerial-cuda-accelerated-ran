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

"""Python translation of ``nr_matlab/channel/fadingChanCDL2.m``."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as torch_functional
from scipy.signal import lfilter

from aerial_lls.runtime.numerical_policy import active_dtype_policy, resolve_device


def fadingChanCDL2(txSamp, Chan, _SimCtrl, currentTime):
    """Apply the continuous-time ray realization retained by ``genCDL2``."""

    if isinstance(txSamp, torch.Tensor) or resolve_device().type == "cuda":
        return fadingChanCDL2_torch(
            txSamp=txSamp, Chan=Chan, _SimCtrl=_SimCtrl, currentTime=currentTime
        )

    tx_samp = np.asarray(txSamp)
    current_time = float(currentTime)
    _validate_runtime_state(tx_samp, Chan, current_time)

    num_samples = tx_samp.shape[0]
    num_paths = np.asarray(Chan.CDL2_pathFilters).shape[1]
    state_length = max(int(Chan.lenFir) - 1, 0)
    expected_state_shape = (state_length, num_paths, int(Chan.Nin))
    time_tolerance = 64.0 * np.spacing(max(1.0, abs(current_time)))
    is_continuous_call = (
        hasattr(Chan, "CDL2_nextTime")
        and abs(float(Chan.CDL2_nextTime) - current_time) <= time_tolerance
    )
    has_valid_state = (
        hasattr(Chan, "CDL2_filterState")
        and np.asarray(Chan.CDL2_filterState).shape == expected_state_shape
    )

    if is_continuous_call and has_valid_state:
        filter_state = np.asarray(Chan.CDL2_filterState).copy()
    else:
        filter_state = np.zeros(expected_state_shape, dtype=np.complex128)

    rx_samp_sum = np.zeros((num_samples, int(Chan.Nout)), dtype=np.complex128)
    sample_times = current_time + np.arange(num_samples) * float(Chan.T_samp)
    chunk_length = 4096

    path_filters = np.asarray(Chan.CDL2_pathFilters)
    ray_initial = np.asarray(Chan.CDL2_rayInitialCoefficients)
    ray_doppler = np.asarray(Chan.CDL2_rayDopplerHz)
    for input_index in range(int(Chan.Nin)):
        input_signal = tx_samp[:, input_index]
        for path_index in range(num_paths):
            numerator = path_filters[:, path_index]
            if state_length:
                delayed_signal, final_state = lfilter(
                    numerator,
                    [1.0],
                    input_signal,
                    zi=filter_state[:, path_index, input_index],
                )
                filter_state[:, path_index, input_index] = final_state
            else:
                delayed_signal = numerator[0] * input_signal

            ray_coefficients = ray_initial[path_index, :, input_index, :].reshape(
                (-1, int(Chan.Nout))
            )
            active_rays = np.any(ray_coefficients != 0, axis=1)
            if not np.any(active_rays):
                continue
            ray_coefficients = ray_coefficients[active_rays, :]
            path_ray_doppler = ray_doppler[path_index, active_rays]

            for first_sample in range(0, num_samples, chunk_length):
                last_sample = min(first_sample + chunk_length, num_samples)
                ray_phasors = np.exp(
                    1j
                    * 2.0
                    * np.pi
                    * sample_times[first_sample:last_sample, None]
                    * path_ray_doppler[None, :]
                )
                path_gains = ray_phasors @ ray_coefficients
                rx_samp_sum[first_sample:last_sample, :] += (
                    delayed_signal[first_sample:last_sample, None] * path_gains
                )

    Chan.CDL2_filterState = filter_state
    Chan.CDL2_nextTime = current_time + num_samples * float(Chan.T_samp)
    return rx_samp_sum, Chan


def fadingChanCDL2_torch(txSamp, Chan, _SimCtrl, currentTime):
    """Torch-native continuous-ray CDL2 filtering and Doppler evolution."""

    del _SimCtrl
    device = txSamp.device if isinstance(txSamp, torch.Tensor) else resolve_device()
    policy = active_dtype_policy()
    tx_samp = torch.as_tensor(txSamp, dtype=policy.complex, device=device)
    current_time = float(currentTime)
    _validate_runtime_state_torch(
        tx_samp=tx_samp, Chan=Chan, current_time=current_time, device=device
    )

    num_samples = int(tx_samp.shape[0])
    num_inputs = int(Chan.Nin)
    num_outputs = int(Chan.Nout)
    state_length = max(int(Chan.lenFir) - 1, 0)
    path_filters = _channel_tensor(
        Chan=Chan, field_name="CDL2_pathFilters", dtype=policy.complex, device=device
    )
    ray_initial = _channel_tensor(
        Chan=Chan,
        field_name="CDL2_rayInitialCoefficients",
        dtype=policy.complex,
        device=device,
    )
    ray_doppler = _channel_tensor(
        Chan=Chan, field_name="CDL2_rayDopplerHz", dtype=policy.real, device=device
    )
    num_paths = int(path_filters.shape[1])
    expected_state_shape = (state_length, num_paths, num_inputs)
    time_tolerance = 64.0 * np.spacing(max(1.0, abs(current_time)))
    is_continuous_call = (
        hasattr(Chan, "CDL2_nextTime")
        and abs(float(Chan.CDL2_nextTime) - current_time) <= time_tolerance
    )
    retained_state = getattr(Chan, "CDL2_filterState_torch", None)
    has_valid_state = (
        isinstance(retained_state, torch.Tensor)
        and tuple(retained_state.shape) == expected_state_shape
        and retained_state.device == device
        and retained_state.dtype == policy.complex
    )
    if is_continuous_call and has_valid_state:
        filter_state = retained_state.clone()
    else:
        filter_state = torch.zeros(
            expected_state_shape, dtype=policy.complex, device=device
        )

    if state_length:
        # One grouped convolution evaluates every input/path FIR.  Ordering is
        # input-major then path-major, matching the state tensor permutation.
        grouped_input = (
            tx_samp.transpose(0, 1)[:, None, :]
            .expand(num_inputs, num_paths, num_samples)
            .reshape(1, num_inputs * num_paths, num_samples)
        )
        grouped_filters = (
            path_filters.transpose(0, 1)[None, :, :]
            .expand(num_inputs, num_paths, int(Chan.lenFir))
            .reshape(num_inputs * num_paths, 1, int(Chan.lenFir))
            .flip(-1)
        )
        full = torch_functional.conv1d(
            grouped_input,
            grouped_filters,
            padding=state_length,
            groups=num_inputs * num_paths,
        ).reshape(num_inputs, num_paths, num_samples + state_length)
        delayed = full[..., :num_samples].clone()
        state_input_path = filter_state.permute(2, 1, 0)
        consumed_state = min(state_length, num_samples)
        delayed[..., :consumed_state] += state_input_path[..., :consumed_state]
        final_state = full[..., num_samples : num_samples + state_length].clone()
        if num_samples < state_length:
            final_state[..., : state_length - num_samples] += state_input_path[
                ..., num_samples:
            ]
        filter_state = final_state.permute(2, 1, 0).contiguous()
    else:
        delayed = (
            tx_samp.transpose(0, 1)[:, None, :] * path_filters[0, :][None, :, None]
        )

    rx_samp_sum = torch.zeros(
        (num_samples, num_outputs), dtype=policy.complex, device=device
    )
    sample_times = current_time + torch.arange(
        num_samples, dtype=policy.real, device=device
    ) * float(Chan.T_samp)
    chunk_length = 4096
    for first_sample in range(0, num_samples, chunk_length):
        last_sample = min(first_sample + chunk_length, num_samples)
        phasors = torch.exp(
            1j
            * 2.0
            * torch.pi
            * sample_times[first_sample:last_sample, None, None]
            * ray_doppler[None, :, :]
        ).to(policy.complex)
        path_gains = torch.einsum("npr,prio->npio", phasors, ray_initial)
        rx_samp_sum[first_sample:last_sample] = torch.einsum(
            "ipn,npio->no",
            delayed[:, :, first_sample:last_sample],
            path_gains,
        )

    Chan.CDL2_filterState_torch = filter_state
    Chan.CDL2_nextTime = current_time + num_samples * float(Chan.T_samp)
    return rx_samp_sum, Chan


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


def _validate_runtime_state_torch(tx_samp, Chan, current_time, device) -> None:
    required_fields = (
        "Nin",
        "Nout",
        "lenFir",
        "T_samp",
        "CDL2_pathFilters",
        "CDL2_rayInitialCoefficients",
        "CDL2_rayDopplerHz",
    )
    for field_name in required_fields:
        if not hasattr(Chan, field_name):
            raise ValueError(f"Chan.{field_name} is required.")
    if tx_samp.ndim != 2 or tx_samp.shape[1] != int(Chan.Nin):
        raise ValueError("txSamp must have one column per channel input antenna.")
    if not np.isfinite(current_time) or current_time < 0:
        raise ValueError("currentTime must be a finite nonnegative scalar.")
    path_filters = _channel_tensor(
        Chan=Chan,
        field_name="CDL2_pathFilters",
        dtype=active_dtype_policy().complex,
        device=device,
    )
    if path_filters.ndim != 2 or path_filters.shape[0] != int(Chan.lenFir):
        raise ValueError("CDL2_pathFilters must contain Chan.lenFir rows.")
    ray_state = _channel_tensor(
        Chan=Chan,
        field_name="CDL2_rayInitialCoefficients",
        dtype=active_dtype_policy().complex,
        device=device,
    )
    num_paths = int(path_filters.shape[1])
    if (
        ray_state.ndim != 4
        or ray_state.shape[0] != num_paths
        or ray_state.shape[2] != int(Chan.Nin)
        or ray_state.shape[3] != int(Chan.Nout)
    ):
        raise ValueError("CDL2 ray coefficient dimensions do not match the channel.")
    ray_doppler = _channel_tensor(
        Chan=Chan,
        field_name="CDL2_rayDopplerHz",
        dtype=active_dtype_policy().real,
        device=device,
    )
    if tuple(ray_doppler.shape) != tuple(ray_state.shape[:2]):
        raise ValueError(
            "CDL2_rayDopplerHz dimensions do not match the ray coefficients."
        )


def _validate_runtime_state(tx_samp, Chan, current_time) -> None:
    required_fields = (
        "Nin",
        "Nout",
        "lenFir",
        "T_samp",
        "CDL2_pathFilters",
        "CDL2_rayInitialCoefficients",
        "CDL2_rayDopplerHz",
    )
    for field_name in required_fields:
        if not hasattr(Chan, field_name):
            raise ValueError(f"Chan.{field_name} is required.")
    if tx_samp.ndim != 2 or tx_samp.shape[1] != int(Chan.Nin):
        raise ValueError("txSamp must have one column per channel input antenna.")
    if not np.isfinite(current_time) or current_time < 0:
        raise ValueError("currentTime must be a finite nonnegative scalar.")
    path_filters = np.asarray(Chan.CDL2_pathFilters)
    if path_filters.ndim != 2 or path_filters.shape[0] != int(Chan.lenFir):
        raise ValueError("CDL2_pathFilters must contain Chan.lenFir rows.")
    num_paths = path_filters.shape[1]
    ray_state = np.asarray(Chan.CDL2_rayInitialCoefficients)
    if (
        ray_state.ndim != 4
        or ray_state.shape[0] != num_paths
        or ray_state.shape[2] != int(Chan.Nin)
        or ray_state.shape[3] != int(Chan.Nout)
    ):
        raise ValueError("CDL2 ray coefficient dimensions do not match the channel.")
    if np.asarray(Chan.CDL2_rayDopplerHz).shape != ray_state.shape[:2]:
        raise ValueError(
            "CDL2_rayDopplerHz dimensions do not match the ray coefficients."
        )


__all__ = ["fadingChanCDL2", "fadingChanCDL2_torch"]

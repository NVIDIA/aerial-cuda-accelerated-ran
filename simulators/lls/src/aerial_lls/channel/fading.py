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

"""Line-by-line translation seed for ``nr_matlab/channel/fadingChan.m``."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as torch_functional

from aerial_lls.runtime.numerical_policy import (
    active_dtype_policy,
    active_fidelity_mode,
    resolve_device,
)


def fadingChan(txSamp, Chan, SimCtrl, currentTime):
    """Pass time-domain samples through a pre-generated fading channel filter."""

    if isinstance(txSamp, torch.Tensor) or resolve_device().type == "cuda":
        return fadingChan_torch(
            txSamp=txSamp, Chan=Chan, SimCtrl=SimCtrl, currentTime=currentTime
        )

    txSamp = np.asarray(txSamp).T

    Nout = Chan.Nout
    Nin = Chan.Nin
    _, lenSamp = txSamp.shape

    NbatchSamp = Chan.NbatchSamp
    t_batch = Chan.T_samp * NbatchSamp
    lenFir = Chan.lenFir
    Nbatch = math.ceil(lenSamp / NbatchSamp)

    startBatch = math.floor(currentTime / t_batch)
    chanMatrix = Chan.chanMatrix

    rxSampSum = np.zeros((Nout, lenSamp), dtype=np.result_type(txSamp, chanMatrix))
    for idxIn in range(Nin):
        for idxOut in range(Nout):
            inBuff = np.zeros(lenFir - 1, dtype=np.result_type(txSamp, chanMatrix))
            for idxBatch in range(Nbatch):
                startSamp = idxBatch * NbatchSamp
                endSamp = min((idxBatch + 1) * NbatchSamp, lenSamp)
                sampIn = txSamp[idxIn, startSamp:endSamp]
                chanBatch = chanMatrix[idxIn, idxOut, :, idxBatch + startBatch].reshape(
                    lenFir
                )
                sampOut, inBuff = _filter_fir(chanBatch, sampIn, inBuff)
                rxSampSum[idxOut, startSamp:endSamp] = (
                    rxSampSum[idxOut, startSamp:endSamp] + sampOut
                )

    rxSampSum = rxSampSum.T
    return rxSampSum


def fadingChan_torch(txSamp, Chan, SimCtrl, currentTime):
    """Torch-native batched time-varying FIR channel application."""

    del SimCtrl
    device = txSamp.device if isinstance(txSamp, torch.Tensor) else resolve_device()
    policy = active_dtype_policy()
    values = torch.as_tensor(txSamp, dtype=policy.complex, device=device).transpose(
        0, 1
    )
    channel = getattr(Chan, "chanMatrix_torch", None)
    if channel is None or channel.device != device or channel.dtype != policy.complex:
        channel = torch.as_tensor(Chan.chanMatrix, dtype=policy.complex, device=device)
        Chan.chanMatrix_torch = channel

    num_inputs = int(Chan.Nin)
    num_outputs = int(Chan.Nout)
    sample_count = values.shape[1]
    batch_samples = int(Chan.NbatchSamp)
    fir_length = int(Chan.lenFir)
    batch_period = float(Chan.T_samp) * batch_samples
    num_batches = math.ceil(sample_count / batch_samples)
    start_batch = math.floor(float(currentTime) / batch_period)
    if start_batch + num_batches > channel.shape[3]:
        raise ValueError(
            "TDL channel realization is shorter than the requested sample interval"
        )

    if active_fidelity_mode() == "fast":
        return _fading_chan_batched_fast(
            values=values,
            channel=channel,
            num_inputs=num_inputs,
            num_outputs=num_outputs,
            sample_count=sample_count,
            batch_samples=batch_samples,
            fir_length=fir_length,
            num_batches=num_batches,
            start_batch=start_batch,
        ).transpose(0, 1)

    result = torch.zeros(
        (num_outputs, sample_count), dtype=policy.complex, device=device
    )
    for input_index in range(num_inputs):
        for output_index in range(num_outputs):
            state = torch.zeros(fir_length - 1, dtype=policy.complex, device=device)
            for batch_index in range(num_batches):
                start = batch_index * batch_samples
                end = min((batch_index + 1) * batch_samples, sample_count)
                samples = values[input_index, start:end]
                taps = channel[input_index, output_index, :, start_batch + batch_index]
                full = torch_functional.conv1d(
                    samples.reshape(1, 1, -1),
                    taps.flip(0).reshape(1, 1, -1),
                    padding=fir_length - 1,
                ).reshape(-1)
                output = full[: samples.numel()].clone()
                if state.numel():
                    count = min(state.numel(), output.numel())
                    output[:count] += state[:count]
                prior_state = state
                state = full[samples.numel() : samples.numel() + fir_length - 1].clone()
                if samples.numel() < prior_state.numel():
                    state[: prior_state.numel() - samples.numel()] += prior_state[
                        samples.numel() :
                    ]
                result[output_index, start:end] += output
    return result.transpose(0, 1)


def _fading_chan_batched_fast(
    values,
    channel,
    num_inputs,
    num_outputs,
    sample_count,
    batch_samples,
    fir_length,
    num_batches,
    start_batch,
):
    """Apply every input/output FIR pair with one grouped convolution per batch."""

    pair_count = num_inputs * num_outputs
    state = torch.zeros(
        (num_inputs, num_outputs, fir_length - 1),
        dtype=values.dtype,
        device=values.device,
    )
    result = torch.zeros(
        (num_outputs, sample_count), dtype=values.dtype, device=values.device
    )
    for batch_index in range(num_batches):
        start = batch_index * batch_samples
        end = min((batch_index + 1) * batch_samples, sample_count)
        length = end - start
        pair_input = (
            values[:, start:end, None]
            .permute(0, 2, 1)
            .expand(num_inputs, num_outputs, length)
            .reshape(1, pair_count, length)
        )
        pair_filters = (
            channel[
                :num_inputs,
                :num_outputs,
                :,
                start_batch + batch_index,
            ]
            .reshape(pair_count, fir_length)
            .flip(-1)
            .reshape(pair_count, 1, fir_length)
        )
        full = torch_functional.conv1d(
            pair_input,
            pair_filters,
            padding=fir_length - 1,
            groups=pair_count,
        ).reshape(num_inputs, num_outputs, length + fir_length - 1)
        output = full[..., :length].clone()
        if state.shape[-1]:
            consumed = min(state.shape[-1], length)
            output[..., :consumed] += state[..., :consumed]
        prior_state = state
        state = full[..., length : length + fir_length - 1].clone()
        if length < prior_state.shape[-1]:
            state[..., : prior_state.shape[-1] - length] += prior_state[..., length:]
        result[:, start:end] = output.sum(dim=0)
    return result


def _filter_fir(b, x, zi):
    y_full = np.convolve(x, b)
    y = y_full[: len(x)].copy()
    if zi.size:
        consumed = min(zi.size, len(y))
        y[:consumed] += zi[:consumed]
    zf = y_full[len(x) : len(x) + len(b) - 1]
    if zf.size < len(b) - 1:
        zf = np.pad(zf, (0, len(b) - 1 - zf.size))
    if len(x) < zi.size:
        zf[: zi.size - len(x)] += zi[len(x) :]
    return y, zf

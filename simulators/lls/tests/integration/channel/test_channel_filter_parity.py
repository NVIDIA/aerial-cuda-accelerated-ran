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

"""Parity checks for piecewise-constant fading filters and their genie view."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.signal import lfilter

from aerial_lls.channel.cdl import CdlRealization, apply_cdl_channel_per_symbol
from aerial_lls.channel.fading import fadingChan, fadingChan_torch
from aerial_lls.channel.fading_cdl import fadingChanCDL2_torch
from aerial_lls.channel.tdl import (
    apply_tdl_channel,
    apply_tdl_channels_batched,
    tdl_frequency_response_for_slot,
)
from aerial_lls.runtime.numerical_policy import RuntimeConfig


def _runtime(precision: str = "fp64", fidelity: str = "exact"):
    return RuntimeConfig.create(
        device="cpu",
        fidelity=fidelity,
        precision=precision,
        noise_backend="threefry",
        backend="original",
    ).activated()


def _fixture(batch_samples: int):
    samples = np.arange(1, 8, dtype=np.complex128).reshape(-1, 1)
    taps = np.array([1, 2, 3, 4, 5], dtype=np.complex128)
    batches = (len(samples) + batch_samples - 1) // batch_samples
    matrix = np.broadcast_to(taps[None, None, :, None], (1, 1, 5, batches)).copy()
    reference = lfilter(taps, [1.0], samples[:, 0]).reshape(-1, 1)
    return samples, matrix, reference


@pytest.mark.parametrize("batch_samples", [2, 7])
def test_numpy_fading_preserves_short_batch_filter_state(batch_samples: int) -> None:
    samples, matrix, reference = _fixture(batch_samples)
    channel = SimpleNamespace(
        Nin=1,
        Nout=1,
        NbatchSamp=batch_samples,
        T_samp=1.0,
        lenFir=5,
        chanMatrix=matrix,
    )
    with _runtime():
        result = fadingChan(samples, channel, None, 0.0)
    np.testing.assert_allclose(result, reference)


@pytest.mark.parametrize("fidelity", ["exact", "fast"])
@pytest.mark.parametrize("batch_samples", [2, 7])
def test_torch_fading_preserves_short_batch_filter_state(
    fidelity: str, batch_samples: int
) -> None:
    samples, matrix, reference = _fixture(batch_samples)
    channel = SimpleNamespace(
        Nin=1,
        Nout=1,
        NbatchSamp=batch_samples,
        T_samp=1.0,
        lenFir=5,
        chanMatrix=matrix,
    )
    with _runtime(fidelity=fidelity):
        result = fadingChan_torch(torch.from_numpy(samples), channel, None, 0.0)
    np.testing.assert_allclose(result.numpy(), reference)


@pytest.mark.parametrize("fast", [False, True])
def test_tdl_preserves_short_batch_filter_state(fast: bool) -> None:
    samples, matrix, reference = _fixture(2)
    config = SimpleNamespace(
        input_antennas=1,
        output_antennas=1,
        batch_samples=2,
        sample_period_seconds=1.0,
        fir_length=5,
        gain=1.0,
        delay_seconds=0.0,
        cfo_hz=0.0,
    )
    result = apply_tdl_channel(
        torch.from_numpy(samples),
        torch.from_numpy(matrix),
        config,
        slot_index=0,
        numerology=0,
        fast=fast,
    )
    np.testing.assert_allclose(result.numpy(), reference)


def test_batched_tdl_preserves_short_batch_filter_state() -> None:
    samples, matrix, reference = _fixture(2)
    config = SimpleNamespace(
        input_antennas=1,
        output_antennas=1,
        batch_samples=2,
        sample_period_seconds=1.0,
        fir_length=5,
        gain=1.0,
        delay_seconds=0.0,
        cfo_hz=0.0,
    )
    inputs = torch.from_numpy(np.concatenate((samples, 2 * samples), axis=1))
    matrices = torch.from_numpy(np.stack((matrix, matrix), axis=0))
    result = apply_tdl_channels_batched(
        inputs,
        matrices,
        (config, config),
        slot_index=0,
        numerology=0,
    )
    # The batched API sums UE waveforms onto the shared receive antenna.
    np.testing.assert_allclose(result[:, 0].numpy(), 3 * reference[:, 0])


@pytest.mark.parametrize("fast", [False, True])
def test_per_symbol_cdl_preserves_short_batch_filter_state(fast: bool) -> None:
    samples, matrix, reference = _fixture(2)
    realization = CdlRealization(
        path_filters=torch.empty(0),
        ray_initial=torch.empty(0),
        ray_doppler_hz=torch.empty(0),
        batched_matrix=torch.from_numpy(matrix),
        batch_samples=2,
    )
    config = SimpleNamespace(
        sample_period_seconds=1.0,
        gain=1.0,
        delay_seconds=0.0,
        cfo_hz=0.0,
    )
    result = apply_cdl_channel_per_symbol(
        torch.from_numpy(samples),
        realization,
        config,
        current_time_seconds=0.0,
        fast=fast,
    )
    np.testing.assert_allclose(result.numpy(), reference)


def test_tdl_genie_uses_active_batch_snapshot() -> None:
    matrix = torch.tensor([1.0, 2.0, 3.0], dtype=torch.complex128).reshape(1, 1, 1, 3)
    config = SimpleNamespace(
        batch_samples=5,
        sample_period_seconds=1.0,
        gain=1.0,
        delay_seconds=0.0,
    )
    carrier = SimpleNamespace(
        numerology=0,
        symbols_per_slot=3,
        cp_long=0,
        cp_short=0,
        fft_size=4,
        subcarriers=4,
    )
    response = tdl_frequency_response_for_slot(matrix, config, carrier, slot_index=0)
    expected = torch.tensor([1.0, 2.0, 2.0], dtype=torch.complex128)
    torch.testing.assert_close(response[0, 0], expected.expand(4, 3))


def test_cdl2_cached_tensors_follow_active_precision() -> None:
    channel = SimpleNamespace(
        Nin=1,
        Nout=1,
        lenFir=2,
        T_samp=1.0,
        CDL2_pathFilters=np.array([[1.0], [0.5]], dtype=np.complex128),
        CDL2_rayInitialCoefficients=np.ones((1, 1, 1, 1), dtype=np.complex128),
        CDL2_rayDopplerHz=np.zeros((1, 1)),
    )
    with _runtime(precision="fp32", fidelity="fast"):
        fadingChanCDL2_torch(
            torch.ones((3, 1), dtype=torch.complex64), channel, None, 0.0
        )
    with _runtime(precision="fp64", fidelity="fast"):
        result, _ = fadingChanCDL2_torch(
            torch.ones((3, 1), dtype=torch.complex128), channel, None, 0.0
        )
    assert result.dtype == torch.complex128
    assert channel.CDL2_pathFilters_torch.dtype == torch.complex128
    assert channel.CDL2_rayInitialCoefficients_torch.dtype == torch.complex128
    assert channel.CDL2_rayDopplerHz_torch.dtype == torch.float64

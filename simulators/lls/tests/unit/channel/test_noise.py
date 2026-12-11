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

"""Noise draws advance their owner while respecting caller RNG/stream scopes."""

from types import SimpleNamespace

import pytest
import torch

from aerial_lls.channel.noise import addNoise
from aerial_lls.runtime.numerical_policy import RuntimeConfig

# Prefixes of the first two 64-sample managed draws at seed 123 / SNR 10,
# recorded from the unchanged managed path before this fix. Both components
# pin the legacy seed, real-before-imag draw order, and advancing sequence.
_MANAGED_DRAW_PREFIXES = {
    "cpu": [
        [
            (-0.07694365617297017 - 0.10667091785504697j),
            (0.31186426378612553 + 0.27960248831619416j),
            (0.1605394328693892 - 0.1675833043859161j),
            (0.313143718575641 + 0.07882184476013979j),
        ],
        [
            (-0.026154871346886297 - 0.025700020761103226j),
            (-0.2782227580079216 - 0.43038081492922087j),
            (0.2863670008052014 - 0.00895130341303984j),
            (0.20813536377892033 - 0.3368980937660627j),
        ],
    ],
    "cuda": [
        [
            (-0.11279532254058469 - 0.07507614419234299j),
            (-0.08939859281337546 + 0.4733357085505479j),
            (0.0073293991037900325 - 0.2592291913753115j),
            (-0.05747314933239612 - 0.14849151236823138j),
        ],
        [
            (0.07411847413429336 - 0.34144035518742705j),
            (0.30824526690054627 + 0.10702370351000061j),
            (-0.02500208189799792 - 0.13754658645073606j),
            (0.11522105348807142 + 0.19819692383081575j),
        ],
    ],
}


@pytest.fixture(params=["cpu", "cuda"])
def noise_device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    device = torch.device(request.param)
    devices = [torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        with RuntimeConfig.create(
            device=str(device), fidelity="fast", precision="fp32", noise_backend="torch"
        ).activated():
            yield device


def _default_generator(device):
    return (
        torch.cuda.default_generators[torch.cuda.current_device()]
        if device.type == "cuda"
        else torch.random.default_generator
    )


def test_omitted_control_draws_advance_and_reproduce_from_seed(noise_device) -> None:
    source = torch.zeros(64, dtype=torch.complex64, device=noise_device)
    generator = _default_generator(noise_device)
    generator.manual_seed(123)
    first, second = addNoise(source, 10), addNoise(source, 10)
    assert not torch.equal(first, second)
    generator.manual_seed(123)
    assert torch.equal(addNoise(source, 10), first)
    assert torch.equal(addNoise(source, 10), second)


def test_managed_control_owns_independent_advancing_noise(noise_device) -> None:
    source = torch.zeros(64, dtype=torch.complex128, device=noise_device)
    controls = [
        SimpleNamespace(matlabRngStream=SimpleNamespace(seed=123)) for _ in range(2)
    ]
    generator = _default_generator(noise_device)
    state = generator.get_state().clone()
    first, second = addNoise(source, 10, controls[0]), addNoise(source, 10, controls[0])
    expected = torch.tensor(
        _MANAGED_DRAW_PREFIXES[noise_device.type],
        dtype=source.dtype,
        device=noise_device,
    )
    assert torch.equal(first[:4], expected[0])
    assert torch.equal(second[:4], expected[1])
    assert not torch.equal(first, second)
    assert torch.equal(addNoise(source, 10, controls[1]), first)
    assert torch.equal(addNoise(source, 10, controls[1]), second)
    assert torch.equal(generator.get_state(), state)


def test_ambient_noise_respects_rng_scope_restoration(noise_device) -> None:
    devices = [torch.cuda.current_device()] if noise_device.type == "cuda" else []
    generator = _default_generator(noise_device)
    source = torch.zeros(32, dtype=torch.complex64, device=noise_device)
    state = generator.get_state().clone()
    with torch.random.fork_rng(devices=devices):
        addNoise(source, 10)
        assert not torch.equal(generator.get_state(), state)
    assert torch.equal(generator.get_state(), state)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_noise_retains_caller_stream_and_input() -> None:
    default = torch.cuda.current_stream()
    caller = torch.cuda.Stream()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        with RuntimeConfig.create(
            device="cuda", fidelity="fast", precision="fp32", noise_backend="torch"
        ).activated():
            with torch.cuda.stream(caller):
                source = torch.zeros(64, dtype=torch.complex64, device="cuda")
                first, second = addNoise(source, 10), addNoise(source, 10)
                assert torch.cuda.current_stream() == caller
                difference = (first != second).any()
                unchanged = (source == 0).all()
            default.wait_stream(caller)
            assert difference.item()
            assert unchanged.item()
    assert torch.cuda.current_stream() == default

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

"""Authored CFO history advances explicitly, independently of constant caches."""

from __future__ import annotations

import cmath
import json
import math
from collections.abc import Iterator
from dataclasses import replace

import pytest
import torch

from aerial_lls.pusch import PuschCaseConfig
from aerial_lls.pusch.equalizer import _apply_pusch_weighted_cfo_history
from aerial_lls.runtime.resources import RuntimeResourceRegistry, bind_runtime_resources
from aerial_lls.runtime.telemetry import RuntimeTelemetry
from tests._paths import TEST_ROOT


@pytest.fixture(params=[False, True], ids=["fallback", "worker-registry"])
def cfo_device(request: pytest.FixtureRequest, device: str) -> Iterator[str]:
    registry = (
        RuntimeResourceRegistry(
            torch.device(device), RuntimeTelemetry(), reuse_worker_resources=False
        )
        if request.param
        else None
    )
    try:
        with bind_runtime_resources(registry):
            yield device
    finally:
        if registry is not None:
            registry.close()


@pytest.fixture(params=["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
def device(request: pytest.FixtureRequest) -> str:
    if request.param.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    return request.param


def _history_config(seed: complex, *, enabled: bool = True) -> PuschCaseConfig:
    path = TEST_ROOT / "fixtures/tc7201/tc7201_lls_semantic_manifest.json"
    config = PuschCaseConfig.from_semantic_manifest(json.loads(path.read_text()))
    return replace(
        config,
        allocation=replace(
            config.allocation, layers=1, start_prb_one_based=1, rb_size=1
        ),
        receiver=replace(
            config.receiver,
            weighted_average_cfo_enabled=enabled,
            cfo_estimation_enabled=True,
            subslot_processing_option=0,
        ),
        fo_compensation_buffer=seed,
        fo_forget_coefficient=0.5,
    )


def _apply_history(
    config: PuschCaseConfig, angle: float, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    estimate = torch.ones((1, 1, 12), dtype=torch.complex128, device=device)
    return _apply_pusch_weighted_cfo_history(
        config=config,
        receive_grid=torch.zeros((12, 14, 1), dtype=torch.complex128, device=device),
        channel_estimates=(estimate, estimate),
        cfo_user_configs=None,
        layer_groups=None,
        complex_dtype=torch.complex128,
        noise=torch.ones(1, dtype=torch.float64, device=device),
        real_dtype=torch.float64,
        cfo=torch.tensor([[angle]], dtype=torch.float64, device=device),
    )


def test_independent_cfo_calls_preserve_authored_history(cfo_device: str) -> None:
    config = _history_config(0.37 + 0.19j)
    angle_a, buffer_a = _apply_history(config, 0.1, cfo_device)
    snapshot = buffer_a.clone()
    _apply_history(config, 0.25, cfo_device)
    repeated_angle, repeated_buffer = _apply_history(config, 0.1, cfo_device)
    assert torch.equal(angle_a, repeated_angle)
    assert torch.equal(buffer_a, snapshot)
    assert torch.equal(repeated_buffer, snapshot)
    assert buffer_a.data_ptr() != repeated_buffer.data_ptr()


def test_cfo_history_advances_only_when_explicitly_carried(cfo_device: str) -> None:
    config = _history_config(0.53 + 0.21j)
    _, first = _apply_history(config, 0.1, cfo_device)
    carried = replace(config, fo_compensation_buffer=complex(first.item()))
    angle, second = _apply_history(carried, 0.25, cfo_device)
    expected = 0.5 * carried.fo_compensation_buffer + 0.5 * 10 ** (-0.05) * cmath.exp(
        2j * math.pi * 0.25
    )
    torch.testing.assert_close(
        second,
        torch.tensor([expected], dtype=second.dtype, device=cfo_device),
        rtol=1e-12,
        atol=1e-12,
    )
    assert angle.item() == pytest.approx(cmath.phase(expected) / (2 * math.pi))


def test_disabled_cfo_output_does_not_expose_cached_storage(cfo_device: str) -> None:
    config = _history_config(0.71 + 0.29j, enabled=False)
    _, first = _apply_history(config, 0.1, cfo_device)
    first.add_(1)
    _, second = _apply_history(config, 0.1, cfo_device)
    assert second.item() == config.fo_compensation_buffer

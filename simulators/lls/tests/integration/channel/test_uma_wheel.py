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

"""Optional real-wheel differential checks; native UMa has no wheel dependency."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
import torch

from aerial_lls.channel.uma.config import UmaArray, UmaConfig
from aerial_lls.channel.uma.wheel import sample_uma_reference


@pytest.mark.parametrize("field", ["xpr", "powers", "phi_n_m_AoA"])
def test_reference_fixed_state_check_detects_changed_cluster_fields(field: str) -> None:
    from aerial_lls.channel.uma.sampling import sample_uma
    from aerial_lls.channel.uma.wheel import _same_realization

    state = sample_uma(UmaConfig(los=False), seed=4)
    assert _same_realization(state, state)
    changed = replace(state.clusters, **{field: getattr(state.clusters, field) + 0.1})
    assert not _same_realization(state, replace(state, clusters=changed))


@pytest.mark.gpu
@pytest.mark.parametrize("outdoor,los", [(True, True), (True, False), (False, False)])
@pytest.mark.parametrize("ports", [1, 2])
def test_shared_state_uma_cir_and_cfr_match_wheel(
    outdoor: bool, los: bool, ports: int
) -> None:
    pytest.importorskip("gpu3gppchan")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from aerial_lls.channel.uma.synthesis import uma_cir, uma_frequency_response

    config = UmaConfig(
        outdoor=outdoor,
        los=los,
        ue_array=UmaArray(polarization_deg=(0.0,) if ports == 1 else (0.0, 90.0)),
        velocity_mps=(3.0 / 3.6, 0.0, 0.0),
    )
    times = torch.tensor([0.0, 0.00025, 0.0005], dtype=torch.float64)
    reference = sample_uma_reference(config, seed=42, times_seconds=times)
    actual_cir = uma_cir(reference.realization, times_seconds=times)
    assert torch.equal(
        actual_cir.delay_samples.cpu(), reference.cir.delay_samples.cpu()
    )
    expected = reference.cir.coefficients.to(actual_cir.coefficients)
    relative = torch.linalg.vector_norm(
        actual_cir.coefficients - expected
    ) / torch.linalg.vector_norm(expected)
    assert relative < 2e-4
    frequencies = torch.arange(-2048, 2048, dtype=torch.float64) * 30e3
    actual = uma_frequency_response(
        reference.realization, times_seconds=times, frequencies_hz=frequencies
    )
    expected = reference.cfr.to(actual)
    relative = torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(
        expected
    )
    assert relative < 2e-4
    power_gap = 10 * torch.log10(
        actual.abs().square().sum() / expected.abs().square().sum()
    )
    assert abs(power_gap) < 0.01


@pytest.mark.gpu
def test_reference_uma_fixed_geometry_queries_do_not_redraw_state() -> None:
    pytest.importorskip("gpu3gppchan")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    config = replace(UmaConfig(los=False), velocity_mps=(1.0, 0.0, 0.0))
    first = sample_uma_reference(config, seed=7, times_seconds=[0.0])
    later = sample_uma_reference(config, seed=7, times_seconds=[0.0, 0.001])
    assert torch.equal(
        first.realization.clusters.randomPhases, later.realization.clusters.randomPhases
    )
    assert first.realization.link == later.realization.link
    assert torch.equal(first.cir.coefficients, later.cir.coefficients[..., :1])


@pytest.mark.gpu
@pytest.mark.parametrize("outdoor,los", [(True, True), (True, False), (False, False)])
@pytest.mark.parametrize(
    "dtype,device",
    [(torch.float32, "cpu"), (torch.float32, "cuda:0"), (torch.float64, "cuda:0")],
)
def test_shared_state_uma_oriented_downlink_with_propagation(
    outdoor: bool, los: bool, dtype: torch.dtype, device: str | torch.device
) -> None:
    pytest.importorskip("gpu3gppchan")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from aerial_lls.channel.uma.synthesis import uma_cir, uma_frequency_response

    config = UmaConfig(
        outdoor=outdoor,
        los=los,
        uplink=False,
        include_propagation_delay=True,
        ue_array=UmaArray(polarization_deg=(0.0, 90.0)),
        bs_orientation_deg=(47.0, 9.0, 13.0),
        ue_orientation_deg=(0.0, 14.0, 7.0),
        velocity_mps=(2.0, 0.0, 0.0),
        ue_xyz_m=(120.0, 47.0, 1.5),
    )
    times = [0.0, 0.00025, 0.00073]
    reference = sample_uma_reference(
        config, seed=83, times_seconds=times, dtype=dtype, device=device
    )
    actual = uma_cir(reference.realization, times_seconds=times)
    assert torch.equal(actual.delay_samples, reference.cir.delay_samples)
    expected = reference.cir.coefficients.to(actual.coefficients)
    assert (
        torch.linalg.vector_norm(actual.coefficients - expected)
        / torch.linalg.vector_norm(expected)
        < 2e-4
    )
    actual_cfr = uma_frequency_response(
        reference.realization,
        times_seconds=times,
        frequencies_hz=reference.frequencies_hz,
    )
    expected_cfr = reference.cfr.to(actual_cfr)
    assert (
        torch.linalg.vector_norm(actual_cfr - expected_cfr)
        / torch.linalg.vector_norm(expected_cfr)
        < 2e-4
    )


@pytest.mark.gpu
def test_reference_snapshots_own_buffers_before_next_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("gpu3gppchan")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    config = UmaConfig(los=False, velocity_mps=(30.0, 0.0, 0.0))
    times = [0.0, 0.001, 0.003]
    expected = sample_uma_reference(config, seed=42, times_seconds=times)
    original_clone = torch.Tensor.clone

    def delayed_clone(value: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if value.is_cuda and value.is_complex() and value.ndim == 3:
            # Delay snapshot copies while the wheel's independent stream can
            # overwrite its output buffers during the next time query.
            torch.cuda._sleep(200_000_000)
        return original_clone(value, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "clone", delayed_clone)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        actual = sample_uma_reference(
            config, seed=42, times_seconds=times, device="cuda"
        )
    stream.synchronize()
    torch.testing.assert_close(actual.cir.coefficients.cpu(), expected.cir.coefficients)
    torch.testing.assert_close(actual.cfr.cpu(), expected.cfr)

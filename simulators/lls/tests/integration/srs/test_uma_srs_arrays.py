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

"""Physical-array regressions for the one-port-UE SRS UMa configurations."""

from __future__ import annotations

from dataclasses import fields, replace

import pytest
import torch

from aerial_lls.channel.uma.config import UmaArray, UmaConfig
from aerial_lls.channel.uma.sampling import sample_uma
from aerial_lls.channel.uma.synthesis import uma_cir, uma_frequency_response


def _srs_array() -> UmaArray:
    return UmaArray(m=4, n=8, polarization_deg=(45.0, -45.0), pattern="directional")


@pytest.mark.parametrize("ports", [4, 64])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("uplink", [True, False])
def test_srs_arrays_preserve_physical_dimensions_and_query_determinism(
    ports: int, dtype: torch.dtype, uplink: bool
) -> None:
    config = UmaConfig(
        los=False,
        uplink=uplink,
        velocity_mps=(3.0 / 3.6, 0.0, 0.0),
        bs_array=_srs_array() if ports == 64 else UmaConfig().bs_array,
    )
    state = sample_uma(config, seed=42, dtype=dtype)
    before = torch.random.get_rng_state().clone()
    times = [0.0, 0.00025, 0.0005]
    frequencies = [-48.96e6, 0.0, 48.93e6]
    cir = uma_cir(state, times_seconds=times)
    actual = uma_frequency_response(
        state, times_seconds=times, frequencies_hz=frequencies
    )
    axes = (ports, 1) if uplink else (1, ports)
    assert cir.coefficients.shape == (*axes, cir.delay_samples.numel(), 3)
    assert actual.shape == (*axes, 3, 3)
    assert actual.dtype == (
        torch.complex64 if dtype == torch.float32 else torch.complex128
    )
    assert bool(torch.isfinite(actual).all())
    assert bool((actual.abs().square().sum(dim=(2, 3)) > 0).all())
    torch.testing.assert_close(
        actual,
        uma_frequency_response(state, times_seconds=times, frequencies_hz=frequencies),
        rtol=0,
        atol=0,
    )
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "array",
    [
        UmaArray(n=1),
        UmaArray(n=8),
        UmaArray(n=16),
        UmaArray(n=32),
        UmaArray(n=128),
        UmaArray(m=8, n=4, polarization_deg=(45.0, -45.0)),
        UmaArray(m=4, n=16),
        UmaArray(n=32, polarization_deg=(45.0, -45.0)),
    ],
)
def test_srs_extension_rejects_unqualified_bs_sizes_and_64_port_geometries(
    array: UmaArray,
) -> None:
    with pytest.raises(ValueError):
        UmaConfig(bs_array=array)


def test_64_port_array_rejects_unsupported_three_port_ue() -> None:
    with pytest.raises(ValueError):
        UmaConfig(bs_array=_srs_array(), ue_array=UmaArray(n=3))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_64_port_shared_state_cuda_matches_cpu_without_rng_draws(
    dtype: torch.dtype,
) -> None:
    cpu = sample_uma(UmaConfig(bs_array=_srs_array(), los=False), seed=42, dtype=dtype)
    gpu = replace(
        cpu,
        clusters=replace(
            cpu.clusters,
            **{
                field.name: value.to("cuda:0") if value is not None else None
                for field in fields(cpu.clusters)
                for value in (getattr(cpu.clusters, field.name),)
            },
        ),
    )
    before = torch.cuda.get_rng_state(0).clone()
    times = [0.0, 0.0005]
    frequencies = [-48.96e6, 0.0, 48.93e6]
    expected = uma_frequency_response(
        cpu, times_seconds=times, frequencies_hz=frequencies
    )
    actual = uma_frequency_response(
        gpu, times_seconds=times, frequencies_hz=frequencies
    )
    torch.testing.assert_close(actual.cpu(), expected)
    torch.testing.assert_close(
        actual,
        uma_frequency_response(gpu, times_seconds=times, frequencies_hz=frequencies),
        rtol=0,
        atol=0,
    )
    assert torch.equal(before, torch.cuda.get_rng_state(0))


@pytest.mark.gpu
@pytest.mark.parametrize("uplink", [True, False])
@pytest.mark.parametrize(
    "dtype,device",
    [(torch.float32, "cpu"), (torch.float32, "cuda:0"), (torch.float64, "cuda:0")],
)
def test_64_port_nlos_srs_shared_state_cir_and_cfr_match_wheel(
    uplink: bool, dtype: torch.dtype, device: str
) -> None:
    pytest.importorskip("gpu3gppchan")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from aerial_lls.channel.uma.wheel import sample_uma_reference

    config = UmaConfig(
        bs_array=_srs_array(),
        los=False,
        uplink=uplink,
        velocity_mps=(3.0 / 3.6, 0.0, 0.0),
    )
    times = [0.0, 0.00025, 0.0005]
    reference = sample_uma_reference(
        config, seed=42, times_seconds=times, dtype=dtype, device=device
    )
    actual_cir = uma_cir(reference.realization, times_seconds=times)
    assert torch.equal(actual_cir.delay_samples, reference.cir.delay_samples)
    axes = (64, 1) if uplink else (1, 64)
    assert actual_cir.coefficients.shape[:2] == axes
    expected_cir = reference.cir.coefficients.to(actual_cir.coefficients)
    relative_cir = torch.linalg.vector_norm(
        actual_cir.coefficients - expected_cir
    ) / torch.linalg.vector_norm(expected_cir)
    assert relative_cir < 2e-4
    actual_cfr = uma_frequency_response(
        reference.realization,
        times_seconds=times,
        frequencies_hz=reference.frequencies_hz,
    )
    assert actual_cfr.shape == (*axes, 4096, 3)
    expected_cfr = reference.cfr.to(actual_cfr)
    relative_cfr = torch.linalg.vector_norm(
        actual_cfr - expected_cfr
    ) / torch.linalg.vector_norm(expected_cfr)
    assert relative_cfr < 2e-4
    power_gap_db = 10 * torch.log10(
        actual_cfr.abs().square().sum() / expected_cfr.abs().square().sum()
    )
    assert abs(power_gap_db) < 0.01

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

"""Hand-computed tests of deterministic UMa synthesis."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import pytest
import torch

from aerial_lls.channel.uma.config import UmaArray, UmaConfig
from aerial_lls.channel.uma.state import UmaClusters, UmaLinkParameters, UmaRealization
from aerial_lls.channel.uma.synthesis import uma_cir, uma_frequency_response


def realization(
    *,
    dtype: torch.dtype = torch.float64,
    device: str | torch.device = "cpu",
    **changes: Any,
) -> UmaRealization:
    isotropic = UmaArray(m=1, n=1, polarization_deg=(0.0,), pattern="isotropic")
    config = UmaConfig(
        sample_rate_hz=1e9,
        fft_size=1024,
        bs_array=replace(isotropic, n=4),
        ue_array=isotropic,
        bs_orientation_deg=(0.0, 0.0, 0.0),
        ue_orientation_deg=(0.0, 0.0, 0.0),
        los=False,
        **changes,
    )
    distance = math.dist(config.bs_xyz_m, config.ue_xyz_m)
    d2d = math.dist(config.bs_xyz_m[:2], config.ue_xyz_m[:2])
    link = UmaLinkParameters(
        d2d=d2d,
        d2d_in=0.0,
        d2d_out=d2d,
        d3d=distance,
        d3d_in=0.0,
        d3d_out=distance,
        phi_LOS_AOD=0.0,
        theta_LOS_ZOD=90.0,
        phi_LOS_AOA=0.0,
        theta_LOS_ZOA=90.0,
        losInd=False,
        pathloss=80.0,
        SF=6.0,
        K=0.0,
        DS=100.0,
        ASD=12.0,
        ASA=45.0,
        mu_lgZSD=0.3,
        sigma_lgZSD=0.4,
        mu_offset_ZOD=0.0,
        ZSD=2.0,
        ZSA=8.0,
        delta_tau=0.0,
        h_e=1.0,
    )
    rays = torch.zeros((2, 20), dtype=dtype, device=device)
    clusters = UmaClusters(
        delays=torch.tensor([0.0, 100e-9], dtype=dtype, device=device),
        powers=torch.tensor([0.6, 0.4], dtype=dtype, device=device),
        strongest2clustersIdx=torch.tensor([0, 1], device=device),
        phi_n_m_AoA=rays,
        phi_n_m_AoD=rays,
        theta_n_m_ZOA=rays + 90,
        theta_n_m_ZOD=rays + 90,
        xpr=rays + 10,
        randomPhases=torch.zeros((2, 20, 4), dtype=dtype, device=device),
    )
    return UmaRealization(config, link, clusters)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_known_subclusters_and_cfr_frequency_ramp(dtype: torch.dtype) -> None:
    state = realization(dtype=dtype)
    cir = uma_cir(state, times_seconds=[0.0, 0.1], remove_large_scale_gain=True)
    assert cir.delay_samples.tolist() == [0, 5, 10, 100, 105, 110]
    expected = torch.tensor([10, 6, 4, 10, 6, 4], dtype=dtype) * torch.sqrt(
        torch.tensor([0.6, 0.6, 0.6, 0.4, 0.4, 0.4], dtype=dtype) / 20
    )
    torch.testing.assert_close(
        cir.coefficients[0, 0, :, 0], expected.to(cir.coefficients.dtype)
    )
    torch.testing.assert_close(cir.coefficients[..., 0], cir.coefficients[..., 1])
    frequencies = torch.tensor([-4e6, 0.0, 7e6], dtype=dtype)
    cfr = uma_frequency_response(
        state,
        times_seconds=[0.0],
        frequencies_hz=frequencies,
        remove_large_scale_gain=True,
    )
    wanted = (
        expected[:, None]
        * torch.exp(
            -2j
            * math.pi
            * cir.delay_samples[:, None]
            / state.config.sample_rate_hz
            * frequencies
        )
    ).sum(0)
    torch.testing.assert_close(cfr[0, 0, :, 0], wanted)


def test_colliding_quantized_delays_add_coherently_and_round_half_up() -> None:
    state = realization()
    state = replace(
        state,
        config=replace(state.config, sample_rate_hz=1e6),
        clusters=replace(
            state.clusters, delays=torch.tensor([0.0, 0.5e-6], dtype=state.dtype)
        ),
    )
    cir = uma_cir(state, times_seconds=[0.0], remove_large_scale_gain=True)
    assert cir.delay_samples.tolist() == [0, 1]
    expected = torch.sqrt(torch.tensor([0.6, 0.4], dtype=state.dtype) / 20) * 20
    torch.testing.assert_close(
        cir.coefficients[0, 0, :, 0], expected.to(torch.complex128)
    )


def test_common_gain_removal_preserves_absolute_fading() -> None:
    state = realization()
    raw = uma_cir(state, times_seconds=[0.0, 0.1])
    removed = uma_cir(state, times_seconds=[0.0, 0.1], remove_large_scale_gain=True)
    gain = 10 ** ((-state.link.pathloss + state.link.SF) / 20)
    torch.testing.assert_close(raw.coefficients / gain, removed.coefficients)


def test_doppler_uses_gcs_velocity_with_fixed_geometry_and_no_rng_draws() -> None:
    state = realization(velocity_mps=(3.0, 0.0, 0.0))
    state = replace(
        state, config=replace(state.config, ue_orientation_deg=(30.0, 20.0, 10.0))
    )
    before = torch.random.get_rng_state().clone()
    times = torch.tensor([0.0, 0.00031, 0.00117], dtype=state.dtype)
    cir = uma_cir(state, times_seconds=times, remove_large_scale_gain=True)
    factor = torch.exp(
        2j * math.pi * 3 * state.config.carrier_frequency_hz / 3e8 * times
    )
    torch.testing.assert_close(cir.coefficients, cir.coefficients[..., :1] * factor)
    assert torch.equal(before, torch.random.get_rng_state())
    again = uma_cir(state, times_seconds=times, remove_large_scale_gain=True)
    torch.testing.assert_close(again.coefficients, cir.coefficients, rtol=0, atol=0)


def test_direction_transposes_asymmetric_mimo_without_conjugation() -> None:
    state = realization()
    bs = UmaArray(m=1, n=2, polarization_deg=(-45.0, 45.0), pattern="directional")
    ue = UmaArray(m=1, n=1, polarization_deg=(0.0, 90.0), pattern="isotropic")
    config = replace(
        state.config,
        bs_array=bs,
        ue_array=ue,
        bs_orientation_deg=(17.0, 6.0, 3.0),
        ue_orientation_deg=(25.0, -12.0, 5.0),
    )
    state = replace(
        state,
        config=config,
        clusters=replace(
            state.clusters,
            phi_n_m_AoD=state.clusters.phi_n_m_AoD + 31.0,
            phi_n_m_AoA=state.clusters.phi_n_m_AoA + 54.0,
        ),
    )
    ul = uma_cir(state, times_seconds=[0.0], remove_large_scale_gain=True)
    dl = uma_cir(
        replace(state, config=replace(config, uplink=False)),
        times_seconds=[0.0],
        remove_large_scale_gain=True,
    )
    assert ul.coefficients.shape[:2] == (4, 2)
    torch.testing.assert_close(ul.coefficients, dl.coefficients.transpose(0, 1))
    assert ul.coefficients.imag.abs().max() > 0.1


def test_directional_pattern_uses_integer_degree_lookup_and_backlobe_cap() -> None:
    state = realization()
    bs = replace(state.config.bs_array, pattern="directional")
    state = replace(
        state,
        config=replace(state.config, bs_array=bs),
        clusters=replace(state.clusters, phi_n_m_AoD=state.clusters.phi_n_m_AoD + 180),
    )
    cir = uma_cir(state, times_seconds=[0.0], remove_large_scale_gain=True)
    expected = math.sqrt(0.6 / 20) * 10 * 10 ** ((8 - 30) / 20)
    assert cir.coefficients[0, 0, 0, 0].real.item() == pytest.approx(expected)
    # Quantization belongs to pattern lookup only, not array/field basis rotations.
    below = replace(
        state,
        clusters=replace(
            state.clusters, phi_n_m_AoD=state.clusters.phi_n_m_AoD - 180 + 10.49
        ),
    )
    above = replace(
        state,
        clusters=replace(
            state.clusters, phi_n_m_AoD=state.clusters.phi_n_m_AoD - 180 + 10.51
        ),
    )
    low = uma_cir(below, times_seconds=[0.0], remove_large_scale_gain=True)
    high = uma_cir(above, times_seconds=[0.0], remove_large_scale_gain=True)
    assert high.coefficients[0, 0, 0, 0].real < low.coefficients[0, 0, 0, 0].real


@pytest.mark.parametrize(
    "field,values",
    [
        ("times_seconds", []),
        ("times_seconds", [float("nan")]),
        ("times_seconds", [[0.0]]),
        ("frequencies_hz", []),
        ("frequencies_hz", [float("inf")]),
    ],
)
def test_query_coordinates_reject_invalid_values(
    field: str, values: list[float] | list[list[float]]
) -> None:
    kwargs = dict(times_seconds=[0.0], frequencies_hz=[0.0])
    kwargs[field] = values
    with pytest.raises(ValueError):
        uma_frequency_response(realization(), **kwargs)


def test_nontrivial_rotation_matches_independent_cartesian_field_projection() -> None:
    state = realization()
    config = replace(
        state.config,
        bs_orientation_deg=(17.0, 21.0, -13.0),
        ue_orientation_deg=(-31.0, -9.0, 27.0),
    )
    state = replace(
        state,
        config=config,
        clusters=replace(
            state.clusters,
            phi_n_m_AoA=state.clusters.phi_n_m_AoA + 37.0,
            phi_n_m_AoD=state.clusters.phi_n_m_AoD - 51.0,
            theta_n_m_ZOA=state.clusters.theta_n_m_ZOA - 19.0,
            theta_n_m_ZOD=state.clusters.theta_n_m_ZOD + 23.0,
        ),
    )

    def cartesian_field(
        theta: float,
        phi: float,
        orientation: tuple[float, float, float],
        array: UmaArray,
    ) -> torch.Tensor:
        a, b, g = (math.radians(x) for x in orientation)
        rz = torch.tensor(
            [
                [math.cos(a), -math.sin(a), 0.0],
                [math.sin(a), math.cos(a), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=torch.float64,
        )
        ry = torch.tensor(
            [
                [math.cos(b), 0.0, math.sin(b)],
                [0.0, 1.0, 0.0],
                [-math.sin(b), 0.0, math.cos(b)],
            ],
            dtype=torch.float64,
        )
        rx = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, math.cos(g), -math.sin(g)],
                [0.0, math.sin(g), math.cos(g)],
            ],
            dtype=torch.float64,
        )
        rotation = rz @ ry @ rx
        th, ph = math.radians(theta), math.radians(phi)
        direction = torch.tensor(
            [math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)],
            dtype=torch.float64,
        )
        local = rotation.T @ direction
        t, p = math.acos(local[2]), math.atan2(local[1], local[0])
        e_local_theta = torch.tensor(
            [math.cos(t) * math.cos(p), math.cos(t) * math.sin(p), -math.sin(t)],
            dtype=torch.float64,
        )
        e_local_phi = torch.tensor(
            [-math.sin(p), math.cos(p), 0.0], dtype=torch.float64
        )
        e_theta = torch.tensor(
            [math.cos(th) * math.cos(ph), math.cos(th) * math.sin(ph), -math.sin(th)],
            dtype=torch.float64,
        )
        e_phi = torch.tensor([-math.sin(ph), math.cos(ph), 0.0], dtype=torch.float64)
        outputs = []
        for n in range(array.n):
            zeta = math.radians(array.polarization_deg[0])
            field = rotation @ (
                math.cos(zeta) * e_local_theta + math.sin(zeta) * e_local_phi
            )
            phase = (
                2 * math.pi * float(local[1]) * n * array.horizontal_spacing_wavelengths
            )
            outputs.append(
                torch.stack((field @ e_theta, field @ e_phi)).to(torch.complex128)
                * complex(math.cos(phase), math.sin(phase))
            )
        return torch.stack(outputs)

    ue = cartesian_field(71.0, 37.0, config.ue_orientation_deg, config.ue_array)
    bs = cartesian_field(113.0, -51.0, config.bs_orientation_deg, config.bs_array)
    polarization = torch.tensor(
        [[1.0, 1 / math.sqrt(10)], [1 / math.sqrt(10), 1.0]], dtype=torch.complex128
    )
    expected = (ue @ polarization @ bs.T).T * 10 * math.sqrt(0.6 / 20)
    cir = uma_cir(state, times_seconds=[0.0], remove_large_scale_gain=True)
    torch.testing.assert_close(
        cir.coefficients[:, :, 0, 0], expected, rtol=1e-12, atol=1e-12
    )


def test_los_k_split_and_absolute_propagation_phase() -> None:
    state = realization()
    ratio = 10 ** (0.9) / (1 + 10 ** (0.9))
    state = replace(
        state,
        config=replace(state.config, los=True),
        link=replace(state.link, losInd=True, K=9.0),
        clusters=replace(
            state.clusters, powers=torch.tensor([ratio, 0.0], dtype=state.dtype)
        ),
    )
    cir = uma_cir(state, times_seconds=[0.0], remove_large_scale_gain=True)
    assert cir.delay_samples.tolist() == [0, 5, 10, 100, 105, 110]
    # The native reference stores lambda_0 and d3d in float32, evaluates
    # -2*pi*d3d/lambda_0, then rounds its phase to float32 before sin/cos.
    # At this synthetic geometry its rounded angle is exactly this value.
    phase = -7530.07275390625
    expected = math.sqrt(ratio) * complex(math.cos(phase), math.sin(phase))
    torch.testing.assert_close(
        cir.coefficients[:, :, 0, 0],
        torch.full((4, 1), expected, dtype=torch.complex128),
    )
    assert cir.coefficients[:, :, 1:, :].abs().max().item() == 0.0


def test_propagation_delay_shifts_raster_and_doppler_time() -> None:
    state = realization(velocity_mps=(30.0, 0.0, 0.0))
    with_delay = replace(
        state,
        config=replace(state.config, include_propagation_delay=True),
        link=replace(state.link, delta_tau=2e-8),
    )
    base = uma_cir(state, times_seconds=[0.0], remove_large_scale_gain=True)
    cir = uma_cir(with_delay, times_seconds=[0.0], remove_large_scale_gain=True)
    delay = state.link.d3d / 3e8
    expected_delays = torch.floor(
        (
            torch.tensor(
                [0.0, 5.004735076, 10.009470152, 100.0, 105.004735076, 110.009470152],
                dtype=state.dtype,
            )
            * 1e-9
            + delay
            + 2e-8
        )
        * state.config.sample_rate_hz
        + 0.5
    ).long()
    assert torch.equal(cir.delay_samples, expected_delays)
    phase = 2 * math.pi * 30 * state.config.carrier_frequency_hz / 3e8 * delay
    factor = complex(math.cos(phase), math.sin(phase))
    torch.testing.assert_close(cir.coefficients, base.coefficients * factor)


def test_o2i_synthesis_preserves_nlos_power_without_k_split() -> None:
    state = realization()
    inside = 20.0
    indoor = replace(
        state,
        config=replace(state.config, outdoor=False),
        link=replace(
            state.link,
            d2d_in=inside,
            d2d_out=state.link.d2d - inside,
            d3d_in=inside,
            d3d_out=state.link.d3d - inside,
        ),
    )
    outdoor_cir = uma_cir(state, times_seconds=[0.0], remove_large_scale_gain=True)
    indoor_cir = uma_cir(indoor, times_seconds=[0.0], remove_large_scale_gain=True)
    torch.testing.assert_close(indoor_cir.coefficients, outdoor_cir.coefficients)
    assert indoor_cir.delay_samples.tolist() == [0, 14, 28, 100, 114, 128]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cuda_matches_cpu_and_repeats_without_atomics(dtype: torch.dtype) -> None:
    cpu = realization(dtype=dtype, velocity_mps=(2.0, 3.0, 0.0))
    gpu = realization(dtype=dtype, device="cuda", velocity_mps=(2.0, 3.0, 0.0))
    kwargs = dict(
        times_seconds=[0.0, 0.00017, 0.00231],
        frequencies_hz=[-2e6, 0.0, 3e6],
        remove_large_scale_gain=True,
    )
    expected = uma_frequency_response(cpu, **kwargs)
    actual = uma_frequency_response(gpu, **kwargs)
    torch.testing.assert_close(actual.cpu(), expected)
    torch.testing.assert_close(
        actual, uma_frequency_response(gpu, **kwargs), rtol=0, atol=0
    )

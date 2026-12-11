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

"""Native sampling checks against the pinned UMa probability model."""

from __future__ import annotations

import math
from dataclasses import fields, replace

import pytest
import torch

from aerial_lls.channel.uma.config import UmaConfig
from aerial_lls.channel.uma.sampling import sample_uma


def test_seed_replay_owns_rng() -> None:
    ambient = torch.random.get_rng_state().clone()
    a = sample_uma(UmaConfig(los=True), seed=102)
    b = sample_uma(UmaConfig(los=True), seed=102)
    assert torch.equal(ambient, torch.random.get_rng_state())
    for group in ("link", "clusters"):
        for field in fields(getattr(a, group)):
            x, y = (
                getattr(getattr(a, group), field.name),
                getattr(getattr(b, group), field.name),
            )
            if isinstance(x, torch.Tensor):
                assert torch.equal(x, y), field.name
            else:
                assert x == y, field.name
    c = sample_uma(UmaConfig(los=True), seed=103)
    assert not torch.equal(a.clusters.randomPhases, c.clusters.randomPhases)


@pytest.mark.parametrize(
    ("outdoor", "los", "max_clusters"),
    [(True, True, 12), (True, False, 20), (False, False, 12)],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_conditions_and_finite_physical_state(
    outdoor: bool, los: bool, max_clusters: int, dtype: torch.dtype
) -> None:
    r = sample_uma(UmaConfig(outdoor=outdoor, los=los), seed=17, dtype=dtype)
    assert bool(r.link.losInd) == los
    assert bool(r.link.K == 0) == (not outdoor or not los)
    c = r.clusters
    assert 1 <= c.powers.numel() <= max_clusters
    assert torch.all(c.powers > 0)
    assert 0.98 < c.powers.sum() <= 1.00001  # reference prunes without renormalization
    if not outdoor or not los:
        assert torch.all(c.powers >= c.powers.max() * 10 ** (-2.5) - 1e-7)
    assert torch.all(c.delays >= 0)
    assert torch.all(c.delays[1:] >= c.delays[:-1])
    assert c.delays.max() < 1e-3  # seconds, rather than raw reference nanoseconds
    if not outdoor or not los:
        assert torch.equal(
            c.strongest2clustersIdx, torch.argsort(c.powers, descending=True)[:2]
        )
    assert c.xpr.shape == (c.powers.numel(), 20)
    assert torch.all(c.xpr > 0)
    assert c.randomPhases.shape == (c.powers.numel(), 20, 4)
    assert torch.all(c.randomPhases.abs() <= torch.pi)
    for name in ("theta_n_m_ZOA", "theta_n_m_ZOD"):
        assert torch.all(getattr(c, name) >= 0)
        assert torch.all(getattr(c, name) <= 180)
    for field in fields(c):
        x = getattr(c, field.name)
        if isinstance(x, torch.Tensor) and x.is_floating_point():
            assert x.dtype == dtype
            assert torch.all(torch.isfinite(x))


def test_geometry_pathloss_and_los_anchor() -> None:
    r = sample_uma(
        UmaConfig(bs_xyz_m=(0.0, 0.0, 25.0), ue_xyz_m=(100.0, 0.0, 1.5), los=True),
        seed=3,
    )
    assert r.link.d2d == 100
    assert r.link.d3d == pytest.approx(102.724145, rel=1e-7)
    assert r.link.pathloss == pytest.approx(83.13815667685, abs=1e-6)
    assert r.link.phi_LOS_AOD == 0
    assert r.link.phi_LOS_AOA == 180
    assert r.clusters.phi_n_AoD[0] == r.link.phi_LOS_AOD
    assert r.clusters.phi_n_AoA[0] == r.link.phi_LOS_AOA
    assert r.clusters.theta_n_ZOD[0] == r.link.theta_LOS_ZOD
    assert r.clusters.theta_n_ZOA[0] == r.link.theta_LOS_ZOA


def test_delta_tau_policy() -> None:
    cfg = UmaConfig(los=False)
    disabled = sample_uma(replace(cfg, include_propagation_delay=False), seed=3)
    enabled = sample_uma(replace(cfg, include_propagation_delay=True), seed=3)
    assert disabled.link.delta_tau == 0
    assert 1e-9 < enabled.link.delta_tau < 1e-6
    assert (
        sample_uma(
            replace(cfg, los=True, include_propagation_delay=True), seed=3
        ).link.delta_tau
        == 0
    )


def test_los_large_scale_marginals_and_correlations() -> None:
    # Development seeds are disjoint from the held-out reference qualification.
    config = UmaConfig(los=True)
    values = []
    for seed in range(512):
        link = sample_uma(config, seed=seed).link
        values.append(
            torch.tensor(
                (
                    link.SF / 4,
                    (link.K - 9) / 3.5,
                    (math.log10(link.DS) - 1.8712) / 0.59023193,
                )
            )
        )
    x = torch.stack(values)
    assert torch.all(x.mean(0).abs() < 0.15)
    assert torch.all((x.std(0) - 1).abs() < 0.15)
    corr = torch.corrcoef(x.T)
    assert corr[0, 2].item() == pytest.approx(-0.4, abs=0.12)
    assert corr[1, 2].item() == pytest.approx(-0.4, abs=0.12)
    assert corr[0, 1].item() == pytest.approx(0, abs=0.12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_seed_replay_and_ambient_rng() -> None:
    ambient = torch.cuda.get_rng_state().clone()
    a = sample_uma(UmaConfig(los=False), seed=7, device="cuda")
    b = sample_uma(UmaConfig(los=False), seed=7, device="cuda")
    assert a.clusters.delays.device.type == "cuda"
    assert torch.equal(a.clusters.randomPhases, b.clusters.randomPhases)
    assert torch.equal(ambient, torch.cuda.get_rng_state())


@pytest.mark.parametrize("dtype", [torch.int32, torch.complex64, torch.float16])
def test_invalid_precision_rejected(dtype: torch.dtype) -> None:
    with pytest.raises((ValueError, TypeError), match="dtype|float"):
        sample_uma(UmaConfig(), seed=0, dtype=dtype)


def test_strongest_cluster_coupling_preserves_subcluster_offsets() -> None:
    r = sample_uma(UmaConfig(los=False), seed=94)
    groups = (
        (0, 1, 2, 3, 4, 5, 6, 7, 18, 19),
        (8, 9, 10, 11, 16, 17),
        (12, 13, 14, 15),
    )
    offsets = torch.tensor(
        (
            0.0447,
            -0.0447,
            0.1413,
            -0.1413,
            0.2492,
            -0.2492,
            0.3715,
            -0.3715,
            0.5129,
            -0.5129,
            0.6797,
            -0.6797,
            0.8844,
            -0.8844,
            1.1481,
            -1.1481,
            1.5195,
            -1.5195,
            2.1551,
            -2.1551,
        ),
        dtype=torch.float64,
    )
    c = r.clusters
    for ray, center, spread in (
        (c.phi_n_m_AoA, c.phi_n_AoA, 15),
        (c.phi_n_m_AoD, c.phi_n_AoD, 1.8),
    ):
        for cluster in c.strongest2clustersIdx:
            recovered = (ray[cluster] - center[cluster]) / spread
            for group in groups:
                torch.testing.assert_close(
                    recovered[list(group)].sort().values,
                    offsets[list(group)].sort().values,
                )


@pytest.mark.parametrize(
    ("optional", "expected"), [(False, 103.03752359006074), (True, 103.63153696406943)]
)
def test_nlos_pathloss_policy(optional: bool, expected: float) -> None:
    # Concrete expectations from Table 7.4.1-1, without shadow-fading in PL.
    r = sample_uma(UmaConfig(los=False, optional_nlos_pathloss=optional), seed=3)
    assert r.link.pathloss == pytest.approx(expected, abs=1e-6)
    if optional:
        assert r.link.h_e == 0  # optional pathloss does not draw environment height


def test_building_legacy_penetration_and_indoor_distance_policy() -> None:
    cfg = UmaConfig(los=False, outdoor=False, indoor_distance_m=12.0)
    unattenuated = sample_uma(cfg, seed=6)
    legacy = sample_uma(replace(cfg, building_penetration_loss=4), seed=6)
    assert unattenuated.link.d2d_in == 12.0
    assert unattenuated.link.d3d_in == pytest.approx(12.3268974, rel=1e-7)
    assert 20 <= legacy.link.pathloss - unattenuated.link.pathloss <= 32.5


def test_indoor_distance_sampler_has_conditional_min_uniform_distribution() -> None:
    config = UmaConfig(los=False, outdoor=False)
    distances = torch.tensor(
        [sample_uma(config, seed=s).link.d2d_in for s in range(512)]
    )
    assert torch.all((distances >= 0) & (distances <= 25))
    assert distances.mean().item() == pytest.approx(25 / 3, abs=0.65)


@pytest.mark.parametrize("outdoor", [True, False])
def test_nlos_correlated_large_scale_marginals(outdoor: bool) -> None:
    config = UmaConfig(los=False, outdoor=outdoor)
    samples = []
    for seed in range(512):
        link = sample_uma(config, seed=seed).link
        samples.append((link.SF, math.log10(link.DS)))
    x = torch.tensor(samples)
    means = x.mean(0)
    stds = x.std(0)
    assert means[0].item() == pytest.approx(0, abs=0.75)
    assert means[1].item() == pytest.approx(
        2.38 if not outdoor else 2.42572973, abs=0.05
    )
    assert stds[0].item() == pytest.approx(6 if outdoor else 7, rel=0.12)
    assert stds[1].item() == pytest.approx(0.39 if outdoor else 0.32, rel=0.12)
    assert torch.corrcoef(x.T)[0, 1].item() == pytest.approx(
        -0.4 if outdoor else -0.5, abs=0.12
    )


@pytest.mark.parametrize("version", ["rel18", "rel19"])
def test_release_parameters_change_spreads_and_preserve_geometry(version: str) -> None:
    r = sample_uma(UmaConfig(los=True, parameter_version=version), seed=89)
    other = sample_uma(
        UmaConfig(
            los=True, parameter_version="rel19" if version == "rel18" else "rel18"
        ),
        seed=89,
    )
    assert r.link.pathloss == other.link.pathloss
    assert r.link.SF == other.link.SF
    assert r.link.DS != other.link.DS
    assert r.link.ASD != other.link.ASD


@pytest.mark.parametrize(
    "outdoor,los,mean,sigma",
    [(True, True, 8.0, 4.0), (True, False, 7.0, 3.0), (False, False, 9.0, 5.0)],
)
def test_ray_xpr_and_phase_marginals(
    outdoor: bool, los: bool, mean: float, sigma: float
) -> None:
    # Catch wrong condition columns, dB/linear conversion and phase units.
    clusters = [
        sample_uma(UmaConfig(outdoor=outdoor, los=los), seed=2000 + s).clusters
        for s in range(32)
    ]
    xpr_db = torch.cat([10 * torch.log10(c.xpr).flatten() for c in clusters])
    phase = torch.cat([c.randomPhases.flatten() for c in clusters])
    assert xpr_db.mean().item() == pytest.approx(mean, abs=0.2)
    assert xpr_db.std().item() == pytest.approx(sigma, rel=0.05)
    assert phase.mean().item() == pytest.approx(0, abs=0.05)
    assert phase.square().mean().item() == pytest.approx(math.pi**2 / 3, rel=0.03)


def test_gpu_los_pruning_and_strongest_indices_precede_k_mix() -> None:
    r = sample_uma(UmaConfig(los=True), seed=3)
    c = r.clusters
    # The GPU oracle prunes diffuse powers before injecting the specular ray.
    # Some surviving diffuse powers are therefore below -25 dB of final peak.
    assert bool((c.powers[1:] < c.powers.max() * 10 ** (-2.5)).any())
    k_linear = 10 ** (r.link.K / 10)
    diffuse = c.powers * (1 + k_linear)
    diffuse[0] -= k_linear
    assert torch.equal(
        c.strongest2clustersIdx, torch.argsort(diffuse, descending=True)[:2]
    )

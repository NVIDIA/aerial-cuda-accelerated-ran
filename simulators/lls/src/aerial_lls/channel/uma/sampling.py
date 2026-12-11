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

"""Independent native Torch sampling for one terrestrial UMa serving link.

Sampling follows the reference's UMa columns and Steps 4–10. LSP normals use
population statistics at a fixed point; a spatial consistency grid, topology
sampling and cross-site dependence are outside this fixed-link interface.
The generator belongs to the call and never changes an ambient RNG stream.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Integral

import torch

from .config import UmaConfig
from .parameters import RAY_OFFSETS, SUBCLUSTER_RAYS, UmaParameters, uma_parameters
from .state import UmaClusters, UmaLinkParameters, UmaRealization


class _Random:
    """Owned Torch generator with a single precision/device policy."""

    def __init__(self, seed: int, device: torch.device, dtype: torch.dtype) -> None:
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.device, self.dtype = device, dtype

    def uniform(self, *shape: int) -> torch.Tensor:
        return torch.rand(
            shape, generator=self.generator, device=self.device, dtype=self.dtype
        )

    def normal(self, *shape: int) -> torch.Tensor:
        return torch.randn(
            shape, generator=self.generator, device=self.device, dtype=self.dtype
        )

    def permutation(self, size: int) -> torch.Tensor:
        return torch.randperm(size, generator=self.generator, device=self.device)

    def tensor(
        self, values: Sequence[float] | Sequence[Sequence[float]]
    ) -> torch.Tensor:
        return torch.tensor(values, device=self.device, dtype=self.dtype)


def _los_probability(distance: float, height: float) -> float:
    if distance <= 18:
        return 1.0
    c_prime = 0.0 if height <= 13 else ((height - 13) / 10) ** 1.5
    return min(
        1.0,
        (18 / distance + math.exp(-distance / 63) * (1 - 18 / distance))
        * (1 + c_prime * 1.25 * (distance / 100) ** 3 * math.exp(-distance / 150)),
    )


def _indoor_distance(config: UmaConfig, d2d: float, rng: _Random) -> float:
    if config.outdoor:
        return 0.0
    if config.indoor_distance_m is not None:
        return config.indoor_distance_m
    # Conditional min(U1,U2)*25 law: reject distances outside the serving link.
    # Inverse CDF avoids the reference's bounded rejection-loop fallback.
    maximum = min(d2d, 25.0)
    probability = 1 - (1 - maximum / 25) ** 2
    return 25 * (1 - math.sqrt(1 - float(rng.uniform()) * probability))


def _pathloss(
    config: UmaConfig,
    los: bool,
    d2d: float,
    d3d: float,
    indoor_distance: float,
    rng: _Random,
) -> tuple[float, float]:
    h_bs, h_ut = config.bs_xyz_m[2], config.ue_xyz_m[2]
    fc = config.carrier_frequency_hz / 1e9
    h_e = 0.0
    if not los and config.optional_nlos_pathloss:
        pl = 32.4 + 20 * math.log10(fc) + 30 * math.log10(d3d)
    else:
        g = 0.0 if d2d <= 18 else 1.25 * (d2d / 100) ** 3 * math.exp(-d2d / 150)
        c = 0.0 if h_ut < 13 else ((h_ut - 13) / 10) ** 1.5 * g
        if float(rng.uniform()) <= 1 / (1 + c):
            h_e = 1.0
        else:
            n_steps = int((h_ut - 1.5 - 12) / 3) + 1
            h_e = 12.0 + int(float(rng.uniform()) * n_steps) * 3
        breakpoint = 4 * (h_bs - h_e) * (h_ut - h_e) * fc * 10 / 3
        pl_los = (
            28 + 22 * math.log10(d3d) + 20 * math.log10(fc)
            if d2d <= breakpoint
            else 28
            + 40 * math.log10(d3d)
            + 20 * math.log10(fc)
            - 9 * math.log10(breakpoint**2 + (h_bs - h_ut) ** 2)
        )
        pl = (
            pl_los
            if los
            else max(
                pl_los,
                13.54
                + 39.08 * math.log10(d3d)
                + 20 * math.log10(fc)
                - 0.6 * (h_ut - 1.5),
            )
        )
    return _add_building_penetration(config, pl, h_e, indoor_distance, rng)


def _add_building_penetration(
    config: UmaConfig, pl: float, h_e: float, indoor_distance: float, rng: _Random
) -> tuple[float, float]:
    fc = config.carrier_frequency_hz / 1e9
    indicator = config.building_penetration_loss
    if config.outdoor or indicator == 0:
        return pl, h_e
    if indicator == 4:
        # Legacy policy has its own independent U[0,25] penetration distance.
        return pl + 20 + 0.5 * 25 * float(rng.uniform()), h_e
    high = indicator == 3 or (indicator == 2 and float(rng.uniform()) >= 0.5)
    concrete = 5 + 4 * fc
    if high:
        glass = (
            23 + 0.3 * fc if config.parameter_version == "rel18" else 25.4 + 0.11 * fc
        )
        wall = 5 - 10 * math.log10(
            0.7 * 10 ** (-0.1 * glass) + 0.3 * 10 ** (-0.1 * concrete)
        )
        sigma = 6.5
    else:
        glass = 2 + 0.2 * fc
        wall = 5 - 10 * math.log10(
            0.3 * 10 ** (-0.1 * glass) + 0.7 * 10 ** (-0.1 * concrete)
        )
        sigma = 4.4
    return pl + wall + 0.5 * indoor_distance + sigma * float(rng.normal()), h_e


def _link(config: UmaConfig, rng: _Random) -> tuple[UmaLinkParameters, UmaParameters]:
    dx, dy, dz = (u - b for u, b in zip(config.ue_xyz_m, config.bs_xyz_m))
    d2d, d3d = math.hypot(dx, dy), math.sqrt(dx * dx + dy * dy + dz * dz)
    inside = _indoor_distance(config, d2d, rng)
    # Preserve one LOS draw in forced-state mode; O2I defaults to NLOS.
    drawn_los = float(rng.uniform()) <= _los_probability(
        d2d - inside, config.ue_xyz_m[2]
    )
    los = (drawn_los if config.los is None else config.los) if config.outdoor else False
    table = uma_parameters(
        config.carrier_frequency_hz,
        outdoor=config.outdoor,
        los=los,
        parameter_version=config.parameter_version,
        optional_nlos_pathloss=config.optional_nlos_pathloss,
    )
    pl, h_e = _pathloss(config, los, d2d, d3d, inside, rng)
    factor = rng.tensor(table.sqrt_correlation)
    correlated = factor @ rng.normal(factor.shape[0])
    if config.outdoor and los:
        sf, k, ds, asd, asa, zsd, zsa = (float(x) for x in correlated)
        k = 9 + 3.5 * k
    else:
        sf, ds, asd, asa, zsd, zsa = (float(x) for x in correlated)
        k = 0.0
    h_ut = config.ue_xyz_m[2]
    lgfc = math.log10(max(6.0, config.carrier_frequency_hz / 1e9))
    mu_zsd = max(-0.5, -2.1 * d2d / 1000 - 0.01 * (h_ut - 1.5) + (0.75 if los else 0.9))
    sigma_zsd = 0.4 if los else 0.49
    offset = (
        0.0
        if los
        else 7.66 * lgfc
        - 5.96
        - 10
        ** (
            (0.208 * lgfc - 0.782) * math.log10(max(25.0, d2d))
            + 2.03
            - 0.13 * lgfc
            - 0.07 * (h_ut - 1.5)
        )
    )
    aod = math.degrees(math.atan2(dy, dx))
    aoa = aod + 180 if aod <= 0 else aod - 180
    zod = math.degrees(math.acos(dz / d3d))
    excess = (
        10 ** (-7.4 + 0.2 * float(rng.normal()))
        if config.include_propagation_delay and not los
        else 0.0
    )
    return UmaLinkParameters(
        d2d=d2d,
        d2d_in=inside,
        d2d_out=d2d - inside,
        d3d=d3d,
        d3d_in=d3d * inside / d2d,
        d3d_out=d3d * (1 - inside / d2d),
        phi_LOS_AOD=aod,
        theta_LOS_ZOD=zod,
        phi_LOS_AOA=aoa,
        theta_LOS_ZOA=180 - zod,
        losInd=los,
        pathloss=pl,
        SF=sf * table.sf_std,
        K=k,
        DS=10 ** (table.mu_ds + table.sigma_ds * ds + 9),
        ASD=min(104.0, 10 ** (table.mu_asd + table.sigma_asd * asd)),
        ASA=min(104.0, 10 ** (table.mu_asa + table.sigma_asa * asa)),
        mu_lgZSD=mu_zsd,
        sigma_lgZSD=sigma_zsd,
        mu_offset_ZOD=offset,
        ZSD=min(52.0, 10 ** (mu_zsd + sigma_zsd * zsd)),
        ZSA=min(52.0, 10 ** (table.mu_zsa + table.sigma_zsa * zsa)),
        delta_tau=excess,
        h_e=h_e,
    ), table


def _cluster_delay_power(
    link: UmaLinkParameters, table: UmaParameters, outdoor: bool, rng: _Random
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    count = table.n_clusters
    # Reference DS and intermediate delays are ns; public delays below are s.
    delay_ns = -link.DS * table.r_tau * torch.log(rng.uniform(count).clamp_min(1e-10))
    delay_ns = torch.sort(delay_ns).values
    delay_ns = delay_ns - delay_ns[0]
    powers = torch.exp(
        -delay_ns * (table.r_tau - 1) / (table.r_tau * link.DS)
    ) * 10 ** (-table.xi * rng.normal(count) / 10)
    powers = powers / powers.sum()
    specular = outdoor and link.losInd
    if specular:
        k = link.K
        delay_ns = delay_ns / (
            0.7705 - 0.0433 * k + 0.0002 * k * k + 0.000017 * k * k * k
        )
    keep = powers >= powers.max() * 10 ** (-2.5)
    # The GPU reference prunes and selects subclusters from DIFFUSE powers.
    # Its CPU implementation uses a different order; GPU is our pinned oracle.
    if specular:
        if not bool(keep[0]):
            powers[0] = 0.0
        keep[0] = True
    delay_ns, powers = delay_ns[keep], powers[keep]
    count = powers.numel()
    strongest = torch.argsort(powers, descending=True, stable=True)[:2]
    if count == 1:
        strongest = strongest.repeat(2)
    if specular:
        k_linear = 10 ** (link.K / 10)
        powers = powers / (1 + k_linear)
        powers[0] += k_linear / (1 + k_linear)
    return delay_ns, powers, strongest


def _cluster_angles(
    link: UmaLinkParameters,
    table: UmaParameters,
    outdoor: bool,
    powers: torch.Tensor,
    rng: _Random,
) -> list[torch.Tensor]:
    count = powers.numel()
    specular = outdoor and link.losInd
    c_phi, c_theta = table.c_phi, table.c_theta
    if specular:
        k = link.K
        c_phi *= 1.1035 - 0.028 * k - 0.002 * k * k + 0.0001 * k * k * k
        c_theta *= 1.3086 + 0.0339 * k - 0.0077 * k * k + 0.0002 * k * k * k
    log_ratio = -torch.log((powers / powers.max()).clamp_max(1))
    centers = []
    for spread, base, zenith in (
        (link.ASA, link.phi_LOS_AOA, False),
        (link.ASD, link.phi_LOS_AOD, False),
        (link.ZSA, link.theta_LOS_ZOA if outdoor else 90.0, True),
        (link.ZSD, link.theta_LOS_ZOD + link.mu_offset_ZOD, True),
    ):
        sign = torch.where(rng.uniform(count) < 0.5, 1.0, -1.0)
        prime = (
            spread * log_ratio / max(c_theta, 1e-6)
            if zenith
            else 2 * spread / 1.4 * torch.sqrt(log_ratio) / max(c_phi, 1e-6)
        )
        center = sign * prime + spread / 7 * rng.normal(count) + base
        if specular:
            center = center - (center[0] - base)
        centers.append(center)
    return centers


def _coupled_ray_angles(
    link: UmaLinkParameters,
    table: UmaParameters,
    centers: Sequence[torch.Tensor],
    strongest: torch.Tensor,
    rng: _Random,
) -> list[torch.Tensor]:
    count = centers[0].numel()
    spreads = (table.c_asa, table.c_asd, table.c_zsa, 0.375 * 10**link.mu_lgZSD)
    offsets = rng.tensor(RAY_OFFSETS)
    strongest_set = set(strongest.tolist())
    coupled = []
    for dim, (center, spread) in enumerate(zip(centers, spreads)):
        permutation = torch.empty((count, 20), device=rng.device, dtype=torch.int64)
        for cluster in range(count):
            if cluster in strongest_set:
                for subset in SUBCLUSTER_RAYS:
                    indices = torch.tensor(subset, device=rng.device, dtype=torch.int64)
                    permutation[cluster, indices] = indices[
                        rng.permutation(len(subset))
                    ]
            else:
                permutation[cluster] = rng.permutation(20)
        angles = center[:, None] + spread * offsets[permutation]
        if dim >= 2:
            angles = angles.remainder(360)
            angles = torch.where(angles > 180, 360 - angles, angles)
        coupled.append(angles)
    return coupled


def _clusters(
    link: UmaLinkParameters, table: UmaParameters, outdoor: bool, rng: _Random
) -> UmaClusters:
    delay_ns, powers, strongest = _cluster_delay_power(link, table, outdoor, rng)
    centers = _cluster_angles(link, table, outdoor, powers, rng)
    coupled = _coupled_ray_angles(link, table, centers, strongest, rng)
    count = powers.numel()
    return UmaClusters(
        delays=delay_ns * 1e-9,
        powers=powers,
        strongest2clustersIdx=strongest,
        phi_n_m_AoA=coupled[0],
        phi_n_m_AoD=coupled[1],
        theta_n_m_ZOA=coupled[2],
        theta_n_m_ZOD=coupled[3],
        xpr=10 ** ((table.mu_xpr + table.sigma_xpr * rng.normal(count, 20)) / 10),
        randomPhases=(rng.uniform(count, 20, 4) - 0.5) * (2 * math.pi),
        phi_n_AoA=centers[0],
        phi_n_AoD=centers[1],
        theta_n_ZOA=centers[2],
        theta_n_ZOD=centers[3],
    )


def sample_uma(
    config: UmaConfig,
    *,
    seed: int,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float64,
) -> UmaRealization:
    """Draw an owned UMa realization without changing the global RNG.

    Seeds replay within one Torch backend and precision. Reference RNG sequences
    and identical CPU/CUDA samples are outside the parity contract.

    Args:
        config: Fixed BS/UE positions in metres, GCS orientations in degrees,
            Cartesian velocity in metres/second, arrays and propagation policy.
        seed: Integer seed for this call's independent Torch generator.
        device: Torch device or device string for all returned tensors.
        dtype: Real tensor precision, either torch.float32 or torch.float64.

    Returns:
        Owned link, cluster and ray state. Cluster delays are seconds, link.DS
        is nanoseconds, angles are degrees and ray phases are radians. Ray
        tensors have axes [cluster, ray]; phases add a polarization axis.
    """
    if not isinstance(config, UmaConfig):
        raise TypeError("config must be UmaConfig")
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise TypeError("seed must be an integer")
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("dtype must be torch.float32 or torch.float64")
    rng = _Random(int(seed), torch.device(device), dtype)
    link, table = _link(config, rng)
    return UmaRealization(
        config=config, link=link, clusters=_clusters(link, table, config.outdoor, rng)
    )

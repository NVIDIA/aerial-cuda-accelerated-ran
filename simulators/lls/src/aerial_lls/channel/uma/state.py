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

"""Explicit native UMa state; synthesis never needs a random-number generator."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import torch

from .config import UmaConfig


@dataclass(frozen=True)
class UmaLinkParameters:
    """Reference-named scalar LSPs; distances m, times s, angles degrees.

    ``K``, ``SF`` and ``pathloss`` are dB; spreads are linear (angular spreads
    in degrees). The reference-named ``DS`` is nanoseconds;
    ``delay_spread_seconds`` supplies its SI conversion.
    ``mu_lgZSD`` and ``sigma_lgZSD`` describe log10
    spread. ``delta_tau`` is excess propagation delay in seconds.
    """

    d2d: float
    d2d_in: float
    d2d_out: float
    d3d: float
    d3d_in: float
    d3d_out: float
    phi_LOS_AOD: float
    theta_LOS_ZOD: float
    phi_LOS_AOA: float
    theta_LOS_ZOA: float
    losInd: bool
    pathloss: float
    SF: float
    K: float
    DS: float
    ASD: float
    ASA: float
    mu_lgZSD: float
    sigma_lgZSD: float
    mu_offset_ZOD: float
    ZSD: float
    ZSA: float
    delta_tau: float
    h_e: float

    def __post_init__(self) -> None:
        for descriptor in fields(self):
            value = getattr(self, descriptor.name)
            if not math.isfinite(value):
                raise ValueError(f"{descriptor.name} must be finite")
        if self.losInd not in (False, True):
            raise ValueError("losInd must be zero or one")
        object.__setattr__(self, "losInd", bool(self.losInd))
        for name in (
            "d2d_in",
            "d2d_out",
            "d3d_in",
            "d3d_out",
            "delta_tau",
            "sigma_lgZSD",
            "h_e",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative")
        for name in ("d2d", "d3d", "DS", "ASD", "ASA", "ZSD", "ZSA"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for total, inside, outside in (
            (self.d2d, self.d2d_in, self.d2d_out),
            (self.d3d, self.d3d_in, self.d3d_out),
        ):
            if not math.isclose(total, inside + outside, rel_tol=2e-5, abs_tol=1e-5):
                raise ValueError(
                    "indoor and outdoor distances must sum to total distance"
                )
        if self.d3d < self.d2d:
            raise ValueError("3D distance cannot be shorter than horizontal distance")
        if any(
            not 0 <= getattr(self, name) <= 180
            for name in ("theta_LOS_ZOD", "theta_LOS_ZOA")
        ):
            raise ValueError("LOS zenith angles must be within [0,180] degrees")

    @property
    def delay_spread_seconds(self) -> float:
        """Delay spread in seconds, converted from the raw reference field."""
        return self.DS * 1e-9


@dataclass(frozen=True)
class UmaClusters:
    """Coupled rays in GCS: C clusters, 20 rays each, selected-sector phases.

    Delays are seconds, powers and XPR are linear, angles degrees, phases
    radians. Four phase components are ordered theta-theta, theta-phi,
    phi-theta, phi-phi. The reference boundary converts nanosecond delays.
    All floating tensors use the same float32/float64 precision and device.
    """

    delays: torch.Tensor
    powers: torch.Tensor
    strongest2clustersIdx: torch.Tensor
    phi_n_m_AoA: torch.Tensor
    phi_n_m_AoD: torch.Tensor
    theta_n_m_ZOA: torch.Tensor
    theta_n_m_ZOD: torch.Tensor
    xpr: torch.Tensor
    randomPhases: torch.Tensor
    phi_n_AoA: torch.Tensor | None = None
    phi_n_AoD: torch.Tensor | None = None
    theta_n_ZOA: torch.Tensor | None = None
    theta_n_ZOD: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.delays.ndim != 1 or not 1 <= self.delays.numel() <= 20:
            raise ValueError("delays must have shape [clusters] with 1–20 clusters")
        if self.delays.dtype not in (torch.float32, torch.float64):
            raise ValueError("state precision must be float32 or float64")
        count = self.delays.numel()
        self._validate_tensor_layouts(count)
        self._validate_physical_domains()

    def _validate_tensor_layouts(self, count: int) -> None:
        for descriptor in fields(self):
            name = descriptor.name
            value = getattr(self, name)
            if value is None:
                continue
            if (
                not isinstance(value, torch.Tensor)
                or value.device != self.delays.device
            ):
                raise ValueError(f"{name} must be a tensor on the realization device")
            if name == "strongest2clustersIdx":
                self._validate_cluster_indices(value, count)
                continue
            shape = self._field_shape(name, count)
            if (
                value.shape != shape
                or value.dtype != self.delays.dtype
                or not bool(torch.isfinite(value).all())
            ):
                raise ValueError(
                    f"{name} must be finite with shape {shape} and realization precision"
                )

    @staticmethod
    def _validate_cluster_indices(value: torch.Tensor, count: int) -> None:
        if (
            value.dtype != torch.int64
            or value.shape != (2,)
            or bool(((value < 0) | (value >= count)).any())
        ):
            raise ValueError(
                "strongest2clustersIdx must hold two valid int64 cluster indices"
            )

    @staticmethod
    def _field_shape(name: str, count: int) -> tuple[int, ...]:
        if name == "randomPhases":
            return (count, 20, 4)
        if name in (
            "phi_n_m_AoA",
            "phi_n_m_AoD",
            "theta_n_m_ZOA",
            "theta_n_m_ZOD",
            "xpr",
        ):
            return (count, 20)
        return (count,)

    def _validate_physical_domains(self) -> None:
        if bool((self.delays < 0).any()) or bool(
            (self.delays[1:] < self.delays[:-1]).any()
        ):
            raise ValueError("cluster delays must be nonnegative and sorted")
        if bool((self.powers < 0).any()) or float(self.powers.sum()) <= 0:
            raise ValueError(
                "cluster powers must be nonnegative with positive total power"
            )
        if bool((self.xpr <= 0).any()):
            raise ValueError("linear XPR must be positive")
        for name in ("theta_n_m_ZOA", "theta_n_m_ZOD"):
            value = getattr(self, name)
            if value is not None and bool(((value < 0) | (value > 180)).any()):
                raise ValueError(f"{name} must lie within [0,180] degrees")

    @property
    def nCluster(self) -> int:
        return self.delays.numel()

    @property
    def nRayPerCluster(self) -> int:
        return 20


@dataclass(frozen=True)
class UmaRealization:
    """Fixed geometry, LSPs and ray state independent of any sampler RNG."""

    config: UmaConfig
    link: UmaLinkParameters
    clusters: UmaClusters

    def __post_init__(self) -> None:
        if (self.config.los is not None and self.config.los != self.link.losInd) or (
            not self.config.outdoor and self.link.losInd
        ):
            raise ValueError("link LOS state disagrees with the configured condition")
        d2d = math.hypot(
            self.config.ue_xyz_m[0] - self.config.bs_xyz_m[0],
            self.config.ue_xyz_m[1] - self.config.bs_xyz_m[1],
        )
        d3d = math.dist(self.config.ue_xyz_m, self.config.bs_xyz_m)
        if not math.isclose(
            self.link.d2d, d2d, rel_tol=2e-5, abs_tol=1e-5
        ) or not math.isclose(self.link.d3d, d3d, rel_tol=2e-5, abs_tol=1e-5):
            raise ValueError("link distances disagree with fixed geometry")
        if self.config.outdoor and (self.link.d2d_in > 0 or self.link.d3d_in > 0):
            raise ValueError("outdoor links cannot have indoor distance")

    @property
    def device(self) -> torch.device:
        return self.clusters.delays.device

    @property
    def dtype(self) -> torch.dtype:
        return self.clusters.delays.dtype


@dataclass(frozen=True)
class UmaCir:
    """Quantized taps: integer sample offsets and [rx,tx,tap,time] coefficients."""

    delay_samples: torch.Tensor
    coefficients: torch.Tensor

    def __post_init__(self) -> None:
        if (
            self.delay_samples.ndim != 1
            or self.delay_samples.dtype != torch.int64
            or bool((self.delay_samples < 0).any())
        ):
            raise ValueError("delay_samples must be a nonnegative int64 vector")
        if (
            self.coefficients.ndim != 4
            or self.coefficients.shape[2] != self.delay_samples.numel()
        ):
            raise ValueError(
                "coefficients must have shape [rx,tx,tap,time] matching delay_samples"
            )
        if self.coefficients.dtype not in (
            torch.complex64,
            torch.complex128,
        ) or not bool(torch.isfinite(self.coefficients).all()):
            raise ValueError("coefficients must be finite complex64 or complex128")
        if self.coefficients.device != self.delay_samples.device:
            raise ValueError("tap delays and coefficients must share a device")

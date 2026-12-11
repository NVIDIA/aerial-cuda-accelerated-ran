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

"""Immutable physical configuration for one terrestrial UMa BS–UE link."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Integral

from aerial_lls.common.antenna_arrays import (
    BS_PANEL_PORTS,
    UE_PANEL_PORTS,
    canonical_bs_panel,
    canonical_ue_panel,
)


def _finite(value: float, name: str) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def _vector(value: tuple[float, ...], name: str, length: int = 3) -> tuple[float, ...]:
    result = tuple(float(item) for item in value)
    if len(result) != length or not all(math.isfinite(item) for item in result):
        raise ValueError(f"{name} must contain {length} finite values")
    return result


@dataclass(frozen=True)
class UmaArray:
    """Single physical panel; spacings are wavelengths and slants are degrees.

    Ports follow the reference's row-major M, N, polarization order. ``pattern``
    selects its analytic isotropic (0) or directional (1) element field.
    """

    m: int = 1
    n: int = 1
    polarization_deg: tuple[float, ...] = (0.0,)
    horizontal_spacing_wavelengths: float = 0.5
    vertical_spacing_wavelengths: float = 0.5
    pattern: str = "isotropic"

    def __post_init__(self) -> None:
        for name in ("m", "n"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        polarizations = tuple(float(value) for value in self.polarization_deg)
        if len(polarizations) not in (1, 2) or not all(
            math.isfinite(v) for v in polarizations
        ):
            raise ValueError("one or two finite polarization slants are required")
        object.__setattr__(self, "polarization_deg", polarizations)
        for name in ("horizontal_spacing_wavelengths", "vertical_spacing_wavelengths"):
            value = getattr(self, name)
            _finite(value, name)
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.pattern not in ("isotropic", "directional"):
            raise ValueError(
                "only analytic isotropic and directional fields are supported"
            )

    @property
    def num_ports(self) -> int:
        """Number of physical antenna ports, without virtualization."""
        return self.m * self.n * len(self.polarization_deg)


def _default_bs_array() -> UmaArray:
    return UmaArray(n=2, polarization_deg=(45.0, -45.0), pattern="directional")


@dataclass(frozen=True)
class UmaConfig:
    """Physical geometry and coordinates for a fixed-geometry Doppler channel.

    Orientations are GCS (alpha, beta, gamma) rotations in degrees, with beta
    zero at upright. The wheel boundary maps BS to [beta, alpha, gamma] and UE
    to [beta+90, alpha, gamma], compensating its internal UE beta subtraction.
    Velocity is a Cartesian GCS vector in metres/second. This terrestrial
    delivery supports horizontal motion only: its vertical component is zero.
    ``los=None`` samples the outdoor state; indoor O2I links always use the NLOS
    branch. Legacy building penetration model 4 is supported below 6 GHz only.
    Canonical dual-polarized BS panels have 4 through 256 physical ports;
    canonical UE panels have 1 through 32 ports, in powers of two. Previously
    admitted four-BS-port geometries retain their compatibility behavior.
    """

    carrier_frequency_hz: float = 3.5e9
    sample_rate_hz: float = 122.88e6
    fft_size: int = 4096
    bs_xyz_m: tuple[float, float, float] = (0.0, 0.0, 25.0)
    ue_xyz_m: tuple[float, float, float] = (100.0, 0.0, 1.5)
    outdoor: bool = True
    los: bool | None = None
    bs_array: UmaArray = field(default_factory=_default_bs_array)
    ue_array: UmaArray = field(default_factory=UmaArray)
    bs_orientation_deg: tuple[float, float, float] = (30.0, 6.0, 0.0)
    ue_orientation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    velocity_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    include_propagation_delay: bool = False
    uplink: bool = True
    indoor_distance_m: float | None = None
    building_penetration_loss: int = 0
    parameter_version: str = "rel19"
    optional_nlos_pathloss: bool = False

    def __post_init__(self) -> None:
        self._validate_waveform()
        self._normalize_vectors_and_validate_motion()
        self._validate_condition()
        d2d = self._validate_horizontal_distance()
        self._validate_indoor_distance(d2d)
        self._validate_parameter_model()
        self._validate_height_and_arrays()

    def _validate_waveform(self) -> None:
        for name in ("carrier_frequency_hz", "sample_rate_hz"):
            value = getattr(self, name)
            _finite(value, name)
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if not 0.5e9 <= self.carrier_frequency_hz <= 100e9:
            raise ValueError("UMa carrier frequency must be within 0.5–100 GHz")
        if (
            isinstance(self.fft_size, bool)
            or not isinstance(self.fft_size, Integral)
            or self.fft_size <= 0
        ):
            raise ValueError("fft_size must be a positive integer")

    def _normalize_vectors_and_validate_motion(self) -> None:
        for name in (
            "bs_xyz_m",
            "ue_xyz_m",
            "bs_orientation_deg",
            "ue_orientation_deg",
            "velocity_mps",
        ):
            object.__setattr__(self, name, _vector(getattr(self, name), name))
        if self.velocity_mps[2] != 0:
            raise ValueError("terrestrial UMa supports horizontal velocity only")

    def _validate_condition(self) -> None:
        for name in (
            "outdoor",
            "include_propagation_delay",
            "uplink",
            "optional_nlos_pathloss",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be bool")
        if self.los is not None and not isinstance(self.los, bool):
            raise ValueError("los must be bool or None")
        if not self.outdoor and self.los:
            raise ValueError("indoor O2I does not support forced LOS")

    def _validate_horizontal_distance(self) -> float:
        d2d = math.hypot(
            self.ue_xyz_m[0] - self.bs_xyz_m[0], self.ue_xyz_m[1] - self.bs_xyz_m[1]
        )
        if not 10.0 <= d2d <= 5000.0:
            raise ValueError("UMa horizontal distance must be within 10–5000 metres")
        return d2d

    def _validate_indoor_distance(self, d2d: float) -> None:
        if self.indoor_distance_m is not None:
            _finite(self.indoor_distance_m, "indoor_distance_m")
            if not 0 <= self.indoor_distance_m <= d2d:
                raise ValueError(
                    "indoor distance must lie within the horizontal link distance"
                )
            if self.outdoor and self.indoor_distance_m != 0:
                raise ValueError(
                    "outdoor links cannot specify a positive indoor distance"
                )

    def _validate_parameter_model(self) -> None:
        if (
            isinstance(self.building_penetration_loss, bool)
            or not isinstance(self.building_penetration_loss, Integral)
            or not 0 <= self.building_penetration_loss <= 4
        ):
            raise ValueError("building_penetration_loss must be an integer in [0,4]")
        if self.building_penetration_loss == 4 and self.carrier_frequency_hz >= 6e9:
            raise ValueError(
                "legacy building penetration model 4 requires a carrier below 6 GHz"
            )
        if self.parameter_version not in ("rel18", "rel19"):
            raise ValueError("parameter_version must be rel18 or rel19")

    def _validate_height_and_arrays(self) -> None:
        if not 1.5 <= self.ue_xyz_m[2] <= 22.5 or self.bs_xyz_m[2] <= self.ue_xyz_m[2]:
            raise ValueError(
                "terrestrial UE height must be 1.5–22.5 m and below the BS"
            )
        if not isinstance(self.bs_array, UmaArray) or not isinstance(
            self.ue_array, UmaArray
        ):
            raise ValueError("bs_array and ue_array must be UmaArray values")
        legacy_array = self.bs_array.num_ports == 4 and self.ue_array.num_ports in (
            1,
            2,
        )
        canonical_bs = (
            self.bs_array.num_ports in BS_PANEL_PORTS
            and (self.bs_array.m, self.bs_array.n)
            == canonical_bs_panel(self.bs_array.num_ports)
            and len(self.bs_array.polarization_deg) == 2
        )
        canonical_ue = self.ue_array.num_ports in UE_PANEL_PORTS and (
            self.ue_array.m,
            self.ue_array.n,
            len(self.ue_array.polarization_deg),
        ) == canonical_ue_panel(self.ue_array.num_ports)
        if not (legacy_array or (canonical_bs and canonical_ue)):
            raise ValueError(
                "arrays require canonical BS panels with 4..256 physical ports "
                "and UE panels with 1..32 ports, in powers of two; legacy "
                "four-BS-port/one-or-two-UE-port geometries are also supported"
            )

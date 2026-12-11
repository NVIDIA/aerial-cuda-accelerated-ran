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

"""Borrowed CDL realization inputs, with explicit phase and polarization units."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True, kw_only=True)
class _CdlAntennaGeometry:
    bs_positions: NDArray[np.generic]
    ue_positions: NDArray[np.generic]
    bs_polarization_degrees: NDArray[np.generic]
    ue_polarization_degrees: NDArray[np.generic]


@dataclass(frozen=True, slots=True, kw_only=True)
class _CdlClusterParameters:
    powers: NDArray[np.generic]
    azimuth_departure_degrees: NDArray[np.generic]
    azimuth_arrival_degrees: NDArray[np.generic]
    zenith_departure_degrees: NDArray[np.generic]
    zenith_arrival_degrees: NDArray[np.generic]
    azimuth_departure_spread_degrees: float
    azimuth_arrival_spread_degrees: float
    zenith_departure_spread_degrees: float
    zenith_arrival_spread_degrees: float
    inverse_sqrt_cross_polarization_ratio: float


@dataclass(frozen=True, slots=True, kw_only=True)
class _CdlRayInitialization:
    phase_radians: NDArray[np.generic]
    ray_coupling: NDArray[np.generic]
    los_path_index: int | None
    los_phase_radians: float


@dataclass(frozen=True, slots=True, kw_only=True)
class _CdlSamplingLayout:
    path_filters: NDArray[np.generic]
    fir_length: int
    batch_samples: int
    time_seconds: NDArray[np.generic]


@dataclass(frozen=True, slots=True, kw_only=True)
class _CdlMotion:
    velocity_direction: NDArray[np.generic] | torch.Tensor
    doppler_hz: float


@dataclass(frozen=True, slots=True, kw_only=True)
class _CdlLosAngles:
    azimuth_departure_degrees: torch.Tensor
    azimuth_arrival_degrees: torch.Tensor
    zenith_departure_degrees: torch.Tensor
    zenith_arrival_degrees: torch.Tensor


@dataclass(frozen=True, slots=True, kw_only=True)
class _CdlPolarizedArrays:
    bs_pattern: str
    ue_pattern: str
    bs_slant_radians: torch.Tensor
    ue_slant_radians: torch.Tensor
    bs_positions: torch.Tensor
    ue_positions: torch.Tensor

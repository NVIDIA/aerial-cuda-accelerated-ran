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

"""Channel-neutral propagation configuration contracts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class AwgnChannelConfig:
    snr_db: float
    gain: float
    input_antennas: int
    output_antennas: int
    rng_seed: int
    matrix_rng_seed: int
    matrix_rng_offset: int
    payload_rng_offset: int
    rx_power_scaling_db: float
    fp16_algorithm: int
    cfo_hz: float
    delay_seconds: float
    sample_period_seconds: float
    frame_count: int
    time_domain_simulation: bool
    legacy_numpy_phase_projection: bool
    channel_type: Literal["AWGN", "P2P"] = "AWGN"

    @property
    def time_domain(self) -> bool:
        return bool(self.time_domain_simulation or self.cfo_hz or self.delay_seconds)


@dataclass(frozen=True, slots=True)
class TdlChannelConfig:
    profile: str
    snr_db: float
    gain: float
    cfo_hz: float
    delay_seconds: float
    input_antennas: int
    output_antennas: int
    rng_seed: int
    phase_rng_seed: int
    ul_phase_rng_offset: int
    dl_phase_rng_offset: int
    payload_rng_offset: int
    doppler_hz: float
    sample_rate_hz: float
    sample_period_seconds: float
    frame_count: int
    paths_per_tap: int
    batch_rate_hz: float
    path_delays_ns: tuple[float, ...]
    path_powers_db: tuple[float, ...]
    rx_power_scaling_db: float
    fp16_algorithm: int
    legacy_slot_channel: bool = False

    @property
    def time_domain(self) -> bool:
        return True

    @property
    def phase_uniform_count(self) -> int:
        return (
            self.input_antennas
            * self.output_antennas
            * len(self.path_delays_ns)
            * self.paths_per_tap
            * 2
        )

    @property
    def batch_samples(self) -> int:
        return math.floor(self.sample_rate_hz / self.batch_rate_hz + 0.5)

    @property
    def frame_samples(self) -> int:
        return math.floor(self.frame_count * 10e-3 * self.sample_rate_hz + 0.5)

    @property
    def num_batches(self) -> int:
        return math.ceil(self.frame_samples / self.batch_samples)

    @property
    def fir_tap_indices(self) -> tuple[int, ...]:
        return tuple(
            math.floor(delay * 1e-9 / self.sample_period_seconds + 0.5)
            for delay in self.path_delays_ns
        )

    @property
    def fir_length(self) -> int:
        return self.fir_tap_indices[-1] + 1


@dataclass(frozen=True, slots=True)
class CdlChannelConfig:
    profile: str
    snr_db: float
    gain: float
    cfo_hz: float
    delay_seconds: float
    input_antennas: int
    output_antennas: int
    rng_seed: int
    fixture_seed: int
    fixture_rng_offset: int
    payload_rng_offset: int
    sample_rate_hz: float
    sample_period_seconds: float
    frame_count: int
    numerology: int
    update_rate_type: str
    delay_spread_seconds: float
    doppler_hz: float
    ue_array_size: tuple[int, int, int]
    ue_array_spacing: tuple[float, float]
    ue_polarization_angles: tuple[float, ...]
    ue_antenna_pattern: str
    gnb_array_size: tuple[int, int, int]
    gnb_array_spacing: tuple[float, float]
    gnb_polarization_angles: tuple[float, ...]
    gnb_antenna_pattern: str
    xpr_db: float
    rx_power_scaling_db: float
    fp16_algorithm: int
    aod_override_degrees: float | None = None

    @property
    def time_domain(self) -> bool:
        return True


ChannelConfig = AwgnChannelConfig | TdlChannelConfig | CdlChannelConfig


@dataclass(frozen=True, slots=True)
class AwgnInterferenceConfig:
    count: int
    sir_db: float
    input_antennas: int
    output_antennas: int
    matrix_rng_seed: int
    matrix_rng_offset: int
    gain: float


__all__ = [
    "AwgnChannelConfig",
    "AwgnInterferenceConfig",
    "CdlChannelConfig",
    "ChannelConfig",
    "TdlChannelConfig",
]

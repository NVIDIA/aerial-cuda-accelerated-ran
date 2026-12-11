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

"""Typed SRS-to-native-CDL channel projection for opt-in RKHS cases."""

from __future__ import annotations

from dataclasses import dataclass

from aerial_lls.channel.cdl_parameters import CDL_PARAM

from .config import SrsCarrierConfig, SrsChannelConfig


@dataclass(frozen=True, slots=True)
class SrsCdlConfig:
    """Typed native CDL-B configuration for an SRS RKHS channel.

    Args:
        profile: CDL delay profile name (currently ``CDL-B``).
        fixture_rng_offset: Offset for the authored channel realization.
        natural_ray_coupling: Use the natural ray-coupling order.
        sample_rate_hz: Carrier sample rate in hertz.
        delay_spread_seconds: RMS delay spread in seconds.

    Returns:
        An immutable CDL configuration instance.

    Raises:
        TypeError: If required constructor fields are omitted.

    Examples:
        ``project_srs_cdl_channel(channel, carrier)`` creates an instance.
    """

    profile: str
    aod_override_degrees: float | None
    snr_db: float
    gain: float
    cfo_hz: float
    delay_seconds: float
    input_antennas: int
    output_antennas: int
    rng_seed: int
    fixture_seed: int
    fixture_rng_offset: int
    natural_ray_coupling: bool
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


def project_srs_cdl_channel(
    channel: SrsChannelConfig,
    carrier: SrsCarrierConfig,
) -> SrsCdlConfig:
    """Project an authored SRS CDL-B channel into the native CDL model.

    Args:
        channel: Authored SRS channel parameters.
        carrier: SRS carrier and antenna geometry.

    Returns:
        A typed native CDL-B channel configuration.

    Raises:
        ValueError: If the channel profile or antenna geometry is unsupported.

    Examples:
        ``project_srs_cdl_channel(channel, carrier)``
    """
    if channel.channel_type != "CDL" or channel.delay_profile != "CDL-B":
        raise ValueError("SRS RKHS supports the authored CDL-B channel only")
    if (channel.input_antennas, channel.output_antennas) != (4, 64):
        raise ValueError("SRS RKHS CDL-B requires 4 UE and 64 gNB antennas")
    return SrsCdlConfig(
        profile=channel.delay_profile,
        aod_override_degrees=None,
        snr_db=channel.snr_db,
        gain=channel.gain,
        cfo_hz=channel.cfo_hz,
        delay_seconds=channel.delay_seconds,
        input_antennas=channel.input_antennas,
        output_antennas=channel.output_antennas,
        rng_seed=channel.rng_seed,
        fixture_seed=channel.rng_seed,
        fixture_rng_offset=channel.matrix_rng_offset,
        natural_ray_coupling=True,
        sample_rate_hz=carrier.sample_rate_hz,
        sample_period_seconds=carrier.sample_period_seconds,
        frame_count=1,
        numerology=carrier.numerology,
        update_rate_type="perSample",
        delay_spread_seconds=channel.delay_spread_seconds,
        doppler_hz=10.0,
        ue_array_size=(1, 2, 2),
        ue_array_spacing=(0.5, 0.5),
        ue_polarization_angles=(0.0, 90.0),
        ue_antenna_pattern="isotropic",
        gnb_array_size=(4, 8, 2),
        gnb_array_spacing=(0.5, 0.5),
        gnb_polarization_angles=(0.0, 90.0),
        gnb_antenna_pattern="isotropic",
        xpr_db=float(CDL_PARAM["PCP_B"][4]),
    )


__all__ = ["SrsCdlConfig", "project_srs_cdl_channel"]

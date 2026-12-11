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

"""gpu3gpp adapter helpers that run without the gpu3gppchan package."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch

from _sim_params import sim_params
from aerial_sls.channel.gpu3gpp.channel import (
    _MIN_SPEED_MS,
    _draw_ut_bearing_and_direction,
    _o2i_building_loss_indicator,
    _ue_speed_ms,
)
from aerial_sls.shared.math import make_generator
from aerial_sls.sim_params import SimParams


def test_ut_bearing_and_direction_are_uniform_and_independent() -> None:
    """UT bearing and travel direction cover the circle independently."""
    n = 40_000
    bearing_deg, direction_rad = _draw_ut_bearing_and_direction(n, make_generator(11))

    assert bearing_deg.shape == direction_rad.shape == (n,)
    assert ((bearing_deg >= 0.0) & (bearing_deg < 360.0)).all()
    assert ((direction_rad >= 0.0) & (direction_rad < 2.0 * math.pi)).all()
    # Each octant holds 1/8 of the draws within 5 binomial standard deviations.
    tolerance = 5.0 * math.sqrt(n * (1 / 8) * (7 / 8))
    for octant in (
        torch.floor(bearing_deg / 45.0).long(),
        torch.floor(direction_rad / (math.pi / 4.0)).long(),
    ):
        counts = torch.bincount(octant, minlength=8)
        assert (counts - n / 8).abs().max() < tolerance
    assert abs(torch.corrcoef(torch.stack([bearing_deg, direction_rad]))[0, 1]) < 0.03


def _speed_params(ue_speed_kmh: float | list[float]) -> SimParams:
    p = sim_params(num_tiers=0, num_ues_cell=1, build_codebook=False, build_phy=False)
    return replace(p, ue_speed_kmh=ue_speed_kmh)


@pytest.mark.parametrize(
    ("ue_speed_kmh", "indoor_ms", "outdoor_ms"),
    [(36.0, 10.0, 10.0), ([3.6, 36.0], 1.0, 10.0), (0.0, _MIN_SPEED_MS, _MIN_SPEED_MS)],
)
def test_ue_speed_is_per_ue_and_floored(
    ue_speed_kmh: float | list[float], indoor_ms: float, outdoor_ms: float
) -> None:
    """UE speeds follow indoor/outdoor settings and the minimum speed.

    Args:
        ue_speed_kmh: Scalar speed or indoor/outdoor speed pair in km/h.
        indoor_ms: Expected indoor UE speed in meters per second.
        outdoor_ms: Expected outdoor UE speed in meters per second.
    """
    is_outdoor = torch.tensor([False, True, False])

    speed = _ue_speed_ms(_speed_params(ue_speed_kmh), is_outdoor)

    expected = torch.tensor([indoor_ms, outdoor_ms, indoor_ms], dtype=torch.float64)
    assert speed.dtype == torch.float64 and speed.device.type == "cpu"
    assert torch.allclose(speed, expected, rtol=1e-12)


def test_ue_speed_rejects_more_than_indoor_and_outdoor() -> None:
    """Reject speed lists longer than the indoor/outdoor pair."""
    with pytest.raises(ValueError, match="length 1 or 2"):
        _ue_speed_ms(_speed_params([3.0, 30.0, 60.0]), torch.tensor([True]))


@pytest.mark.parametrize(
    ("carrier_frequency_ghz", "indicator"), [(3.5, 4), (5.99, 4), (6.0, 2), (28.0, 2)]
)
def test_o2i_building_loss_follows_native_below_and_above_6_ghz(
    carrier_frequency_ghz: float, indicator: int
) -> None:
    """Table 7.4.3-3 below 6 GHz, else 50/50 low/high loss; never gpu3gpp's all-low 1.

    Args:
        carrier_frequency_ghz: Carrier frequency in GHz.
        indicator: Expected gpu3gpp building-loss model selector.
    """
    assert _o2i_building_loss_indicator(carrier_frequency_ghz) == indicator

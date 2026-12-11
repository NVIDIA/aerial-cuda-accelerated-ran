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

"""Physical-domain and owned-state contracts for native UMa."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from typing import Any

import pytest
import torch

from aerial_lls.channel.uma import (
    UmaArray,
    UmaCir,
    UmaClusters,
    UmaConfig,
    UmaLinkParameters,
    UmaRealization,
)


def make_link(**changes: Any) -> UmaLinkParameters:
    values = dict(
        d2d=100.0,
        d2d_in=0.0,
        d2d_out=100.0,
        d3d=(100**2 + 23.5**2) ** 0.5,
        d3d_in=0.0,
        d3d_out=(100**2 + 23.5**2) ** 0.5,
        phi_LOS_AOD=0.0,
        theta_LOS_ZOD=103.224,
        phi_LOS_AOA=180.0,
        theta_LOS_ZOA=76.776,
        losInd=True,
        pathloss=85.0,
        SF=-2.0,
        K=9.0,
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
    values.update(changes)
    return UmaLinkParameters(**values)


def make_clusters(dtype: torch.dtype = torch.float64) -> UmaClusters:
    rays = torch.zeros((2, 20), dtype=dtype)
    return UmaClusters(
        delays=torch.tensor([0.0, 1e-7], dtype=dtype),
        powers=torch.tensor([0.75, 0.25], dtype=dtype),
        strongest2clustersIdx=torch.tensor([0, 1]),
        phi_n_m_AoA=rays,
        phi_n_m_AoD=rays,
        theta_n_m_ZOA=rays + 90,
        theta_n_m_ZOD=rays + 90,
        xpr=rays + 10,
        randomPhases=torch.zeros((2, 20, 4), dtype=dtype),
    )


def test_defaults_express_four_by_one_physical_uplink() -> None:
    config = UmaConfig()
    realization = UmaRealization(config, make_link(), make_clusters())
    assert config.bs_array.num_ports == 4
    assert config.ue_array.num_ports == 1
    assert realization.device == torch.device("cpu")
    assert realization.dtype == torch.float64
    assert config.uplink
    with pytest.raises(FrozenInstanceError):
        config.fft_size = 128


@pytest.mark.parametrize(
    "changes",
    [
        dict(carrier_frequency_hz=0),
        dict(sample_rate_hz=float("nan")),
        dict(fft_size=0),
        dict(bs_xyz_m=(0.0, 0.0)),
        dict(ue_xyz_m=(0.0, 0.0, 1.5)),
        dict(velocity_mps=(float("inf"), 0.0, 0.0)),
        dict(bs_orientation_deg=(0.0, 0.0)),
        dict(outdoor=False, los=True),
    ],
)
def test_config_rejects_invalid_physical_inputs(changes: dict[str, Any]) -> None:
    with pytest.raises((ValueError, TypeError)):
        UmaConfig(**changes)


@pytest.mark.parametrize(
    "changes",
    [
        dict(m=0),
        dict(n=1.5),
        dict(polarization_deg=()),
        dict(polarization_deg=(0.0, 90.0, 180.0)),
        dict(horizontal_spacing_wavelengths=-1),
        dict(pattern="custom"),
    ],
)
def test_arrays_reject_unsupported_dimensions_and_patterns(
    changes: dict[str, Any],
) -> None:
    with pytest.raises((ValueError, TypeError)):
        UmaArray(**changes)


@pytest.mark.parametrize(
    "changes",
    [
        dict(DS=-1.0),
        dict(SF=float("inf")),
        dict(d3d=1.0),
        dict(theta_LOS_ZOA=181.0),
        dict(d2d_out=90.0),
        dict(delta_tau=-1.0),
    ],
)
def test_link_rejects_invalid_parameters(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        make_link(**changes)


@pytest.mark.parametrize(
    "field,value",
    [
        ("delays", [-1.0, 1e-7]),
        ("powers", [0.0, 0.0]),
        ("powers", [0.75, -0.25]),
        ("strongest2clustersIdx", [0, 2]),
    ],
)
def test_clusters_reject_invalid_delays_powers_and_indices(
    field: str, value: list[float]
) -> None:
    source = make_clusters()
    dtype = torch.int64 if field == "strongest2clustersIdx" else torch.float64
    with pytest.raises(ValueError):
        replace(source, **{field: torch.tensor(value, dtype=dtype)})


def test_clusters_require_twenty_rays_and_common_precision() -> None:
    source = make_clusters()
    with pytest.raises(ValueError):
        replace(source, xpr=torch.ones((2, 19), dtype=torch.float64))
    with pytest.raises(ValueError):
        replace(source, xpr=source.xpr.float())
    with pytest.raises(ValueError):
        replace(source, randomPhases=torch.full((2, 20, 4), float("nan")))


def test_realization_checks_forced_condition_and_distance_consistency() -> None:
    with pytest.raises(ValueError):
        UmaRealization(UmaConfig(los=False), make_link(), make_clusters())
    with pytest.raises(ValueError):
        UmaRealization(
            UmaConfig(ue_xyz_m=(200.0, 0.0, 1.5)), make_link(), make_clusters()
        )


def test_cir_checks_tap_axis_indices_and_complex_precision() -> None:
    coefficients = torch.ones((4, 2, 2, 3), dtype=torch.complex128)
    cir = UmaCir(torch.tensor([0, 8]), coefficients)
    assert cir.coefficients.shape == (4, 2, 2, 3)
    with pytest.raises(ValueError):
        UmaCir(torch.tensor([0, 8, 9]), coefficients)
    with pytest.raises(ValueError):
        UmaCir(torch.tensor([0.0, 8.0]), coefficients)
    with pytest.raises(ValueError):
        UmaCir(torch.tensor([-1, 8]), coefficients)


@pytest.mark.parametrize(
    "changes",
    [
        dict(indoor_distance_m=-1),
        dict(building_penetration_loss=5),
        dict(parameter_version="rel17"),
        dict(optional_nlos_pathloss=1),
    ],
)
def test_sampling_configuration_rejects_unsupported_parameters(
    changes: dict[str, Any],
) -> None:
    with pytest.raises(ValueError):
        UmaConfig(**changes)


def test_indoor_distance_and_reference_delay_spread_units() -> None:
    config = UmaConfig(
        outdoor=False,
        indoor_distance_m=12.0,
        building_penetration_loss=1,
        parameter_version="rel18",
        optional_nlos_pathloss=True,
    )
    assert config.indoor_distance_m == 12.0
    assert make_link(DS=100.0).delay_spread_seconds == pytest.approx(1e-7)


def test_cluster_centres_can_be_unwrapped_while_ray_zenith_is_bounded() -> None:
    source = make_clusters()
    assert (
        replace(
            source, theta_n_ZOA=torch.tensor([190.0, -10.0], dtype=torch.float64)
        ).nCluster
        == 2
    )
    with pytest.raises(ValueError):
        replace(source, theta_n_m_ZOA=source.theta_n_m_ZOA + 100.0)


@pytest.mark.parametrize("frequency_hz", [6e9, 28e9])
@pytest.mark.parametrize("outdoor", [False, True])
def test_legacy_building_penetration_requires_sub_6ghz(
    frequency_hz: float, outdoor: bool
) -> None:
    with pytest.raises(ValueError, match="below 6 GHz"):
        UmaConfig(
            carrier_frequency_hz=frequency_hz,
            outdoor=outdoor,
            building_penetration_loss=4,
        )


def test_legacy_building_penetration_accepts_sub_6ghz_and_other_models_above() -> None:
    assert UmaConfig(carrier_frequency_hz=5.9e9, building_penetration_loss=4)
    assert UmaConfig(carrier_frequency_hz=6e9, building_penetration_loss=3)


@pytest.mark.parametrize("vertical_mps", [1e-6, 1.0, -0.5])
def test_terrestrial_motion_rejects_vertical_velocity(vertical_mps: float) -> None:
    with pytest.raises(ValueError, match="horizontal"):
        UmaConfig(velocity_mps=(0.0, 0.0, vertical_mps))


def test_terrestrial_motion_accepts_cartesian_horizontal_velocity() -> None:
    assert UmaConfig(velocity_mps=(1.0, -2.0, 0.0)).velocity_mps == (1.0, -2.0, 0.0)


@pytest.mark.parametrize("delay_spread_ns", [0.0, -1.0, float("nan"), float("inf")])
def test_reference_delay_spread_requires_positive_finite_nanoseconds(
    delay_spread_ns: float,
) -> None:
    with pytest.raises(ValueError):
        make_link(DS=delay_spread_ns)

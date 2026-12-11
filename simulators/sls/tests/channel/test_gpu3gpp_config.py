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

"""Offline checks for the gpu3gpp adapter configuration."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
import torch

from _sim_params import sim_params
from aerial_sls import Channel, Phy, Scene, Simulation
from aerial_sls.channel.gpu3gpp import channel as gpu3gpp_channel
from aerial_sls.channel.gpu3gpp.channel import _MIN_SPEED_MS, Gpu3gppChannel
from aerial_sls.geometry.sites import place_base_station_sites
from aerial_sls.geometry.ue import UePlacement, place_user_equipment
from aerial_sls.shared.math import make_generator
from aerial_sls.sim_params import SimParams

pytest.importorskip("gpu3gppchan")

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="gpu3gpp drops need CUDA")


def _ut_configs(
    drop_seed: int, *, ue_speed_kmh: float | list[float] = 3.0
) -> tuple[SimParams, UePlacement, list[Any]]:
    """Return the gpu3gpp UT configs of a fixed 7x3 placement under ``drop_seed``."""
    p = replace(
        sim_params(num_tiers=1, num_ues_cell=10, build_codebook=False, build_phy=False),
        ue_speed_kmh=ue_speed_kmh,
    )
    bs_position = place_base_station_sites(p.num_tiers, p.isd)
    placement = place_user_equipment(p, bs_position, generator=make_generator(7))
    configs = Gpu3gppChannel(p, "UMa")._build_configs(
        placement, bs_position, generator=make_generator(drop_seed)
    )
    return p, placement, configs[3].ut_config


def _bearing_and_direction(uts: list[Any]) -> tuple[torch.Tensor, torch.Tensor]:
    bearing = torch.tensor([ut.ant_panel_orientation[1] for ut in uts], dtype=torch.float64)
    velocity = torch.tensor([ut.velocity for ut in uts], dtype=torch.float64)
    return bearing, velocity


def test_each_ut_gets_its_own_bearing_and_direction_of_motion() -> None:
    """TR 38.901 step 1e/1f: every UT has its own orientation and velocity."""
    p, _placement, uts = _ut_configs(3)
    bearing, velocity = _bearing_and_direction(uts)

    assert len(uts) == p.num_ues
    assert all(ut.ant_panel_orientation[0] == 90.0 for ut in uts)
    assert all(ut.ant_panel_orientation[2] == 0.0 for ut in uts)
    assert ((bearing >= 0.0) & (bearing < 360.0)).all()
    assert bearing.unique().numel() == p.num_ues
    assert (velocity[:, 2] == 0.0).all()
    speed = velocity[:, :2].norm(dim=1)
    assert torch.allclose(speed, torch.full_like(speed, 3.0 / 3.6), rtol=1e-6)
    direction = torch.atan2(velocity[:, 1], velocity[:, 0])
    assert direction.unique().numel() == p.num_ues


def test_ut_bearing_and_direction_are_reproducible_per_seed() -> None:
    first_bearing, first_velocity = _bearing_and_direction(_ut_configs(3)[2])
    again_bearing, again_velocity = _bearing_and_direction(_ut_configs(3)[2])
    other_bearing, other_velocity = _bearing_and_direction(_ut_configs(4)[2])

    assert torch.equal(first_bearing, again_bearing)
    assert torch.equal(first_velocity, again_velocity)
    assert not torch.equal(first_bearing, other_bearing)
    assert not torch.equal(first_velocity, other_velocity)


@pytest.mark.parametrize(
    ("ue_speed_kmh", "indoor_kmh", "outdoor_kmh"),
    [
        (3.0, 3.0, 3.0),
        ([3.0, 30.0], 3.0, 30.0),
        ([30.0, 3.0], 30.0, 3.0),
        ([60.0], 60.0, 60.0),
        (0.0, 0.0, 0.0),
        ([0.0, 30.0], 0.0, 30.0),
    ],
)
def test_each_ut_moves_at_its_own_indoor_or_outdoor_speed(
    ue_speed_kmh: float | list[float], indoor_kmh: float, outdoor_kmh: float
) -> None:
    """Stationary UTs keep the minimum speed that keeps gpu3gpp's Doppler finite."""
    _p, placement, uts = _ut_configs(3, ue_speed_kmh=ue_speed_kmh)
    _bearing, velocity = _bearing_and_direction(uts)
    outdoor = placement.is_ue_outdoor[0]

    assert outdoor.any() and not outdoor.all()
    assert all(ut.outdoor_ind == int(o) for ut, o in zip(uts, outdoor.tolist(), strict=True))
    expected = (torch.where(outdoor, outdoor_kmh, indoor_kmh).double() / 3.6).clamp_min(
        _MIN_SPEED_MS
    )
    assert torch.allclose(velocity[:, :2].norm(dim=1), expected, rtol=1e-6)


def test_ut_configs_ignore_an_ambient_default_device() -> None:
    """Callers may build a drop inside ``with torch.device("cuda")``."""
    p, placement, expected = _ut_configs(3, ue_speed_kmh=[3.0, 30.0])
    bs_position = place_base_station_sites(p.num_tiers, p.isd)
    with torch.device("meta"):
        configs = Gpu3gppChannel(p, "UMa")._build_configs(
            placement, bs_position, generator=make_generator(3)
        )
    assert [ut.velocity for ut in configs[3].ut_config] == [ut.velocity for ut in expected]


def _antenna_config(bs_subarray: tuple[int, int]) -> tuple[Any, Any, int, int]:
    p = sim_params(
        num_tiers=0,
        num_ues_cell=1,
        bs_ant=(12, 8),
        bs_subarray=bs_subarray,
        build_codebook=False,
        build_phy=False,
    )
    bs_position = place_base_station_sites(p.num_tiers, p.isd)
    placement = place_user_equipment(p, bs_position, generator=make_generator(7))
    configs = Gpu3gppChannel(p, "UMa")._build_configs(placement, bs_position)
    panels = configs[3].ant_panel_config
    return panels[0], panels[1], configs[4], configs[5]


@pytest.mark.parametrize(
    ("bs_subarray", "physical_antennas", "virtual_enabled", "virtual_size", "ports"),
    [
        ((3, 1), 192, 1, [1, 1, 4, 8, 2], 64),
        ((3, 2), 192, 1, [1, 1, 4, 4, 2], 32),
        ((1, 1), 192, 0, [1, 1, 12, 8, 2], 192),
    ],
)
def test_bs_subarray_uses_physical_panel_virtualization(
    bs_subarray: tuple[int, int],
    physical_antennas: int,
    virtual_enabled: int,
    virtual_size: list[int],
    ports: int,
) -> None:
    bs_panel, ut_panel, num_bs_ports, num_ut_ports = _antenna_config(bs_subarray)

    assert bs_panel.n_ant == physical_antennas
    assert bs_panel.ant_size == [1, 1, 12, 8, 2]
    assert bs_panel.antenna_virtual_enable == virtual_enabled
    assert bs_panel.antenna_virtual_size == virtual_size
    assert bs_panel.n_ant_port == ports
    assert num_bs_ports == ports
    if virtual_enabled:
        assert bs_panel.antenna_virtual_steering_deg == [0.0, 0.0]
        assert bs_panel.antenna_virtual_coe == []

    assert ut_panel.n_ant == 4
    assert ut_panel.ant_size == [1, 1, 1, 2, 2]
    assert ut_panel.antenna_virtual_enable == 0
    assert ut_panel.n_ant_port == 4
    assert num_ut_ports == 4


@pytest.mark.parametrize("wrap_around", [False, True])
def test_scene_wraparound_reaches_gpu3gpp(wrap_around: bool) -> None:
    p = replace(
        sim_params(num_tiers=1, num_ues_cell=1, isd=500.0, build_codebook=False),
        wrap_around=wrap_around,
    )
    bs_position = place_base_station_sites(p.num_tiers, p.isd)
    placement = place_user_equipment(p, bs_position, generator=make_generator(7))

    configs = Gpu3gppChannel(p, "UMa")._build_configs(placement, bs_position)
    system_config = configs[1]

    assert system_config.enable_ue_mobility_wraparound == int(wrap_around)
    assert system_config.enable_st_mobility_wraparound == 0


@pytest.mark.parametrize(("carrier_frequency_ghz", "indicator"), [(3.5, 4), (28.0, 2)])
def test_o2i_building_loss_indicator_reaches_gpu3gpp(
    carrier_frequency_ghz: float, indicator: int
) -> None:
    p = sim_params(num_tiers=0, num_ues_cell=1, build_codebook=False, build_phy=False)
    p = replace(p, carrier_frequency_ghz=carrier_frequency_ghz)
    bs_position = place_base_station_sites(p.num_tiers, p.isd)
    placement = place_user_equipment(p, bs_position, generator=make_generator(7))

    system_config = Gpu3gppChannel(p, "UMa")._build_configs(placement, bs_position)[1]

    assert system_config.o2i_building_penetr_loss_ind == indicator


def _o2i_loss_db(
    carrier_frequency_ghz: float, monkeypatch: pytest.MonkeyPatch
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """O2I loss gpu3gpp applies to the adapter's UTs on one site, with every link NLOS.

    The loss is each UT's pathloss minus that of the same drop built with gpu3gpp
    indicator 0, which applies no O2I loss. That reference drop redraws the indoor
    distance, which moves gpu3gpp's LOS probability, so both drops are forced NLOS.

    Returns:
        ``(loss_db, indoor_distance_m, indoor)``, each of shape ``(num_ues,)``.
    """
    p = Simulation(
        Scene(
            num_tiers=0,
            num_ues_cell=100,
            bs_ant=(4, 8),
            bs_subarray=(1, 1),
            carrier_frequency_ghz=carrier_frequency_ghz,
        ),
        channel=Channel(backend="gpu3gpp", freq_granularity="prbg"),
        phy=Phy(bandwidth_mhz=10),
    ).build_params()
    bs_position = place_base_station_sites(p.num_tiers, p.isd)
    placement = place_user_equipment(p, bs_position, generator=make_generator(5))

    build_system_config = gpu3gpp_channel._build_system_config

    def pathloss_and_indoor_distance(
        o2i_indicator: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        def nlos_system_config(gpu3gpp: Any, params: SimParams, scenario: str) -> Any:
            system_config = build_system_config(gpu3gpp, params, scenario)
            system_config.force_los_prob = [0.0, 0.0]
            if o2i_indicator is not None:
                system_config.o2i_building_penetr_loss_ind = o2i_indicator
            return system_config

        with monkeypatch.context() as patch:
            patch.setattr(gpu3gpp_channel, "_build_system_config", nlos_system_config)
            drop = Gpu3gppChannel(p, "UMa").gen_drop(
                placement, bs_position, generator=make_generator(5)
            )
        links = drop.states[0][0].chan.get_link_params_host()
        assert len(links) == p.num_ues
        assert not any(link.losInd for link in links)
        return (
            torch.tensor([link.pathloss for link in links], dtype=torch.float64),
            torch.tensor([link.d2d_in for link in links], dtype=torch.float64),
        )

    pathloss_db, indoor_distance_m = pathloss_and_indoor_distance()
    reference_db, _ = pathloss_and_indoor_distance(o2i_indicator=0)
    return pathloss_db - reference_db, indoor_distance_m, ~placement.is_ue_outdoor[0]


@needs_cuda
@pytest.mark.slow
def test_gpu3gpp_applies_the_sub6_o2i_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    """Table 7.4.3-3: 20 dB plus 0.5 dB/m over a uniform 0-25 m indoor distance."""
    loss_db, _indoor_distance_m, indoor = _o2i_loss_db(3.5, monkeypatch)

    assert (loss_db[~indoor] == 0.0).all()
    indoor_loss_db = loss_db[indoor]
    assert ((indoor_loss_db > 20.0 - 1e-3) & (indoor_loss_db < 32.5 + 1e-3)).all()
    assert abs(indoor_loss_db.mean() - 26.25) < 1.0


@needs_cuda
@pytest.mark.slow
def test_gpu3gpp_mixes_low_and_high_loss_buildings_from_6_ghz(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Table 7.4.3-2 at 7 GHz: half the indoor UTs near 13.6 dB, half near 31.4-32.4 dB."""
    loss_db, indoor_distance_m, indoor = _o2i_loss_db(7.0, monkeypatch)

    assert (loss_db[~indoor] == 0.0).all()
    wall_loss_db = (loss_db - 0.5 * indoor_distance_m)[indoor]
    low_db, high_db = wall_loss_db[wall_loss_db < 22.0], wall_loss_db[wall_loss_db >= 22.0]
    assert 0.35 < low_db.numel() / wall_loss_db.numel() < 0.65
    assert abs(low_db.median() - 13.6) < 2.0
    assert abs(high_db.median() - 32.0) < 2.0


@pytest.mark.parametrize(
    ("granularity", "group_rbs", "samples"), [("prb", None, 272), ("prbg", 4, 68), ("prbg", 16, 17)]
)
def test_coarse_cfr_configuration_centres_the_scheduled_band(
    granularity: str, group_rbs: int | None, samples: int
) -> None:
    p = Simulation(
        channel=Channel(backend="gpu3gpp", freq_granularity=granularity, rbs_per_prbg=group_rbs)
    ).build_params()
    bs = place_base_station_sites(p.num_tiers, p.isd)
    placement = place_user_equipment(p, bs, generator=make_generator(7))
    sim_config = Gpu3gppChannel(p, "UMa")._build_configs(placement, bs)[0]
    assert sim_config.n_prb == 272
    assert sim_config.n_prbg == samples
    assert sim_config.fft_size == 3264
    assert sim_config.freq_convert_type == 1

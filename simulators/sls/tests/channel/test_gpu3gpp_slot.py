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

"""gpu3gpp CUDA backend (TR 38.901) — GPU-gated regression tests.

The gpu3gpp backend wraps NVIDIA's ``gpu3gppchan`` CUDA package: its CFR is the
*full* physical channel (pathloss + shadow fading + antenna + small-scale), so
``H = CFR`` and ``prop_loss = 0``. These tests need a CUDA GPU and the
``gpu3gppchan`` package; they are skipped otherwise and marked ``slow`` so the
default offline suite (``-m "not slow"``) never runs them.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

import aerial_sls as sls
from _sim_params import sim_params
from aerial_sls.channel.gpu3gpp.channel import Gpu3gppChannel
from aerial_sls.channel.model import ChannelDrop
from aerial_sls.geometry.sites import place_base_station_sites
from aerial_sls.geometry.ue import place_user_equipment
from aerial_sls.shared.math import make_generator
from aerial_sls.sim_params import SimParams

if not torch.cuda.is_available():  # pragma: no cover - environment gate
    pytest.skip("gpu3gpp backend needs a CUDA GPU", allow_module_level=True)

gpu3gpp = pytest.importorskip("gpu3gppchan")
cp = pytest.importorskip("cupy")

pytestmark = pytest.mark.slow


def _gpu3gpp_drop(
    *,
    seed: int = 7,
    num_ues_cell: int = 4,
    speed_kmh: float = 3.0,
    keep_channel: bool = False,
    bs_ant: tuple[int, int] = (12, 8),
    bs_subarray: tuple[int, int] = (3, 1),
) -> tuple[Gpu3gppChannel, ChannelDrop, SimParams]:
    """Tiny gpu3gpp-backed UMa drop (3 cells via num_tiers=0) for the slot tests."""

    p = sim_params(
        num_tiers=0,
        num_ues_cell=num_ues_cell,
        bw_dl_mhz=10,
        ue_speed_kmh=speed_kmh,
        bs_ant=bs_ant,
        bs_subarray=bs_subarray,
        channel_coherence_slots=1,
        build_codebook=False,
        build_phy=False,
    )
    model = Gpu3gppChannel.for_scenario("UMa", p)
    bs_pos = place_base_station_sites(p.num_tiers, p.isd)
    g = make_generator(seed)
    placement = place_user_equipment(p, bs_pos, generator=g)
    drop = model.gen_drop(placement, bs_pos, generator=g, keep_channel=keep_channel)
    return model, drop, p


@pytest.mark.parametrize(("bs_subarray", "num_tx"), [((3, 1), 64), ((3, 2), 32)])
def test_virtual_subarrays_generate_public_port_channels(
    bs_subarray: tuple[int, int], num_tx: int
) -> None:
    _model, drop, p = _gpu3gpp_drop(
        num_ues_cell=1,
        keep_channel=True,
        bs_subarray=bs_subarray,
    )

    channel = torch.stack(drop.H)
    assert p.num_tx == num_tx
    assert tuple(channel.shape) == (
        p.num_ues,
        p.num_cells,
        p.size_fft,
        p.num_rx,
        num_tx,
    )
    assert torch.isfinite(channel).all()


def _boresight_port_power(
    bs_subarray: tuple[int, int], *, virtualized: bool
) -> NDArray[np.float32]:
    p = sim_params(
        num_tiers=0,
        num_ues_cell=1,
        bw_dl_mhz=10,
        bs_ant=(12, 8),
        bs_subarray=bs_subarray,
        build_codebook=False,
        build_phy=False,
    )
    bs_position = place_base_station_sites(p.num_tiers, p.isd)
    placement = place_user_equipment(p, bs_position, generator=make_generator(19))
    sim_config, system_config, link_config, external_config, *_ = Gpu3gppChannel(
        p, "UMa"
    )._build_configs(placement, bs_position)

    system_config.n_site = 1
    system_config.n_sector_per_site = 1
    system_config.n_ut = 1
    # Wrap-around would move the imposed boresight UE to a different azimuth.
    system_config.enable_ue_mobility_wraparound = 0
    system_config.force_los_prob = [1.0, 1.0]
    system_config.disable_small_scale_fading = 1
    sim_config.run_mode = 0
    sim_config.internal_memory_mode = 2
    sim_config.cpu_only_mode = 0

    bs_panel, ut_panel = external_config.ant_panel_config
    if not virtualized:
        subarray_v, subarray_h = bs_subarray
        bs_panel = gpu3gpp.AntPanelConfig(
            n_ant=p.num_tx,
            ant_size=[1, 1, 12 // subarray_v, 8 // subarray_h, 2],
            ant_spacing=[
                2.5,
                2.5,
                float(p.antenna_bs.sp_h) * subarray_h,
                float(p.antenna_bs.sp_v) * subarray_v,
            ],
            ant_polar_angles=[45.0, -45.0],
            ant_model=1,
        )
    external_config.ant_panel_config = [bs_panel, ut_panel]

    downtilt_deg = 10.0
    elevation_rad = np.deg2rad(downtilt_deg)
    bs_height = 25.0
    ue_height = 1.5
    ue_range = (bs_height - ue_height) / np.sin(elevation_rad)
    external_config.cell_config = [
        gpu3gpp.CellParam(
            cid=0,
            site_id=0,
            loc=gpu3gpp.Coordinate(0.0, 0.0, bs_height),
            ant_panel_idx=0,
            ant_panel_orientation=[downtilt_deg, 0.0, 0.0],
        )
    ]
    external_config.ut_config = [
        gpu3gpp.UtParamCfg(
            uid=0,
            loc=gpu3gpp.Coordinate(float(ue_range * np.cos(elevation_rad)), 0.0, ue_height),
            outdoor_ind=1,
            ant_panel_idx=1,
            ant_panel_orientation=[90.0, 180.0, 0.0],
            velocity=[0.0, 0.0, 0.0],
        )
    ]
    channel = gpu3gpp.StatisticalChannel(
        sim_config=sim_config,
        system_level_config=system_config,
        link_level_config=link_config,
        external_config=external_config,
        rand_seed=19,
    )
    channel.run(active_cell=[0], active_ut=[[0]], continuous_fading=0)
    channel._stream.synchronize()
    link = channel.get_link_params_host()[0]
    assert link.phi_LOS_AOD == pytest.approx(0.0, abs=1e-4)
    assert link.theta_LOS_ZOD == pytest.approx(90.0 + downtilt_deg, abs=1e-4)
    cir = [cp.zeros((1, 1, p.num_rx, p.num_tx, 24), dtype=cp.complex64)]
    channel.get_cir(
        cir_coe=cir,
        cir_norm_delay=[cp.zeros(24, dtype=cp.uint16)],
        cir_n_taps=[cp.zeros(1, dtype=cp.uint16)],
    )
    channel._stream.synchronize()
    return cp.asnumpy(cp.sum(cp.abs(cir[0]) ** 2, axis=(0, 1, 2, 4)))


@pytest.mark.parametrize("bs_subarray", [(3, 1), (3, 2)])
def test_virtual_subarray_has_expected_boresight_gain(bs_subarray: tuple[int, int]) -> None:
    virtual_power = _boresight_port_power(bs_subarray, virtualized=True)
    reference_power = _boresight_port_power(bs_subarray, virtualized=False)
    gain_db = 10.0 * np.log10(virtual_power / reference_power)

    expected_db = 10.0 * np.log10(np.prod(bs_subarray))
    np.testing.assert_allclose(gain_db, expected_db, atol=0.15, rtol=0)


def _corr(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.reshape(-1), b.reshape(-1)
    return float((a.conj() * b).sum().abs() / (a.abs().norm() * b.abs().norm() + 1e-12))


def test_gen_drop_shapes_and_zero_prop_loss() -> None:
    """gen_drop -> per-UE H (numCells, sizeFFT, numRx, numTx); prop_loss is zeros."""
    _model, drop, p = _gpu3gpp_drop(keep_channel=True)

    assert len(drop.H) == p.num_ues
    for h in drop.H:
        assert tuple(h.shape) == (p.num_cells, p.size_fft, p.num_rx, p.num_tx)
        assert torch.isfinite(h.abs()).all()
    # gpu3gpp folds pathloss into H, so prop_loss is identically zero.
    assert tuple(drop.prop_loss.shape) == (p.num_cells, p.num_ues)
    assert torch.count_nonzero(drop.prop_loss) == 0


def test_geometry_sinr_finite_and_sane() -> None:
    """Geometry SINR/RSRP derived from |H|^2 are finite and in a physical range."""
    _model, drop, p = _gpu3gpp_drop()

    assert tuple(drop.geometry_sinr.shape) == (p.num_ues,)
    assert torch.isfinite(drop.geometry_sinr).all()
    assert torch.isfinite(drop.rsrp_serving).all()
    # Loose physical bounds (single-site, 3 sectors): SINR well within +-60 dB,
    # RSRP a negative dBm. Not a tight reference — just a sanity gate.
    assert drop.geometry_sinr.abs().max() < 60.0
    assert (drop.rsrp_serving < 10.0).all()
    assert (drop.serving_cell >= 0).all() and (drop.serving_cell < p.num_cells).all()


def test_gen_slot_shape_and_matches_drop() -> None:
    """gen_slot(islot=1) -> (numUEs, numCells, sizeFFT, numRx, numTx)."""
    model, drop, p = _gpu3gpp_drop()

    h1 = model.gen_slot(drop.states, islot=1)
    assert tuple(h1.shape) == (p.num_ues, p.num_cells, p.size_fft, p.num_rx, p.num_tx)
    assert torch.isfinite(h1.abs()).all()


def test_gen_slot_doppler_decorrelates() -> None:
    """A fast UE's channel decorrelates across many slots (Doppler is live)."""
    # High speed + a large slot gap so the displacement is many wavelengths.
    model, drop, _p = _gpu3gpp_drop(speed_kmh=120.0)
    h_early = model.gen_slot(drop.states, islot=1)
    h_late = model.gen_slot(drop.states, islot=200)
    # Same slot reproduces itself; a far slot has evolved (corr < 1).
    assert _corr(h_early[0, 0], h_early[0, 0]) == pytest.approx(1.0, abs=1e-4)
    assert _corr(h_early[0, 0], h_late[0, 0]) < 0.999


# gpu3gppchan 0.1.6 rejected wrap-around at UMa ISDs below its nominal 500 m.
@pytest.mark.parametrize("isd", [200.0, 500.0])
def test_wraparound_link_distances_match_scene_geometry(isd: float) -> None:
    scene = sls.Scene(
        num_tiers=1,
        num_ues_cell=1,
        isd=isd,
        bs_ant=(2, 2),
        bs_subarray=(1, 1),
    )
    sim = sls.Simulation(
        scene,
        channel=sls.Channel(backend="gpu3gpp", model="UMa", freq_granularity="prbg"),
        phy=sls.Phy(bandwidth_mhz=10),
        runtime=sls.RuntimeContext(device="cpu"),
    )
    p = sim.build_params()
    bs_position = place_base_station_sites(p.num_tiers, p.isd)
    placement = place_user_equipment(p, bs_position, generator=make_generator(7))
    model = Gpu3gppChannel.for_scenario("UMa", p)

    drop = model.gen_drop(placement, bs_position, generator=make_generator(7))
    links = drop.states[0][0].chan.get_link_params_host()
    d2d = torch.tensor([link.d2d for link in links]).reshape(p.num_sites, p.num_ues)

    assert torch.allclose(d2d, placement.dist_bs_ue.cpu(), atol=1e-3, rtol=0)

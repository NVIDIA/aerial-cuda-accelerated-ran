# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Smoke + robustness tests for an installed gpu3gppchan wheel.

Tier 1 (import / config construction) runs anywhere — no cupy or GPU needed.
Tier 2 (FadingChannel / StatisticalChannel GPU runs) is gated by ``REQUIRES_GPU``
and auto-skips when cupy or a CUDA device is unavailable.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import pytest


def _gpu_available() -> bool:
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except (ImportError, RuntimeError):
        return False


REQUIRES_GPU = pytest.mark.skipif(
    not _gpu_available(), reason="no cupy / no CUDA device"
)


def test_import() -> None:
    gil_checker = getattr(sys, "_is_gil_enabled", None)
    gil_before = gil_checker() if gil_checker is not None else None

    import gpu3gppchan

    gil_after = gil_checker() if gil_checker is not None else None
    if gil_before is False and gil_after is not False:
        pytest.fail("importing gpu3gppchan re-enabled the GIL")

    assert gpu3gppchan.__version__
    assert os.path.exists(gpu3gppchan._gpu3gppchan.__file__)


def test_config_construction() -> None:
    import gpu3gppchan

    sim_cfg = gpu3gppchan.SimConfig(
        center_freq_hz=3.5e9, bandwidth_hz=100e6, run_mode=0
    )
    sys_cfg = gpu3gppchan.SystemLevelConfig(
        scenario=gpu3gppchan.Scenario.UMa, n_site=1, n_sector_per_site=1, n_ut=1
    )
    link_cfg = gpu3gppchan.LinkLevelConfig(
        fast_fading_type=1, delay_profile="A", delay_spread=30.0
    )

    assert sim_cfg.center_freq_hz == 3.5e9
    assert sys_cfg.spatial_consistency_level == 2
    assert gpu3gppchan.SystemLevelConfig().spatial_consistency_level == 2
    assert sys_cfg.n_site == 1
    assert sys_cfg.isd == -1.0
    assert gpu3gppchan.SystemLevelConfig().isd == -1.0
    sys_cfg.isd = 200.0
    assert sys_cfg.isd == 200.0
    assert link_cfg.fast_fading_type == 1


@pytest.mark.parametrize("level", [0, 1, 2])
def test_spatial_consistency_level(level: int) -> None:
    import gpu3gppchan as chan

    config = chan.SystemLevelConfig(
        scenario=chan.Scenario.UMa, n_site=1, n_sector_per_site=1, n_ut=1,
        spatial_consistency_level=level,
    )
    assert config.spatial_consistency_level == level
    config.spatial_consistency_level = (level + 1) % 3
    assert config.spatial_consistency_level == (level + 1) % 3


@pytest.mark.parametrize("level", [-1, 3, 256])
def test_invalid_spatial_consistency_level(level: int) -> None:
    import gpu3gppchan as chan

    config = chan.SystemLevelConfig()
    with pytest.raises(ValueError, match="spatial_consistency_level"):
        config.spatial_consistency_level = level
    assert config.spatial_consistency_level == 2
    with pytest.raises(ValueError, match="spatial_consistency_level"):
        chan.SystemLevelConfig(
            scenario=chan.Scenario.UMa, n_site=1, n_sector_per_site=1, n_ut=1,
            spatial_consistency_level=level,
        )


@pytest.mark.parametrize("budget", [1, 16, 32, 65535])
def test_crn_fft_memory_budget(budget: int) -> None:
    import gpu3gppchan as chan

    assert chan.SystemLevelConfig().crn_fft_memory_budget_gib == 32
    config = chan.SystemLevelConfig(
        scenario=chan.Scenario.UMa, n_site=1, n_sector_per_site=1, n_ut=1,
        crn_fft_memory_budget_gib=budget,
    )
    assert config.crn_fft_memory_budget_gib == budget
    config.crn_fft_memory_budget_gib = 16
    assert config.crn_fft_memory_budget_gib == 16


@pytest.mark.parametrize("budget", [-1, 0, 65536, 65552, 2**31 - 1])
def test_invalid_crn_fft_memory_budget(budget: int) -> None:
    import gpu3gppchan as chan

    config = chan.SystemLevelConfig()
    with pytest.raises(ValueError, match="crn_fft_memory_budget_gib"):
        config.crn_fft_memory_budget_gib = budget
    assert config.crn_fft_memory_budget_gib == 32
    with pytest.raises(ValueError, match="crn_fft_memory_budget_gib"):
        chan.SystemLevelConfig(
            scenario=chan.Scenario.UMa, n_site=1, n_sector_per_site=1, n_ut=1,
            crn_fft_memory_budget_gib=budget,
        )


@pytest.mark.parametrize("scenario_name", ["UMa", "UMi", "RMa"])
@pytest.mark.parametrize("options", [{"ut_drop_cells": [0]}, {"force_indoor_ratio": 0.5}])
@pytest.mark.parametrize("explicit_isd", [False, True])
def test_full_system_config_constructor_isd_default(
    scenario_name: str, options: dict, explicit_isd: bool,
) -> None:
    """Full-constructor options preserve omitted defaults and explicit ISD overrides."""
    import gpu3gppchan as chan

    kwargs = dict(options)
    isd = (2500.0 if scenario_name == "RMa" else 350.0) if explicit_isd else -1.0
    if explicit_isd:
        kwargs["isd"] = isd
    config = chan.SystemLevelConfig(
        scenario=getattr(chan.Scenario, scenario_name),
        n_site=1, n_sector_per_site=1, n_ut=1, **kwargs,
    )
    assert config.isd == isd
    assert config.scenario == getattr(chan.Scenario, scenario_name)
    if "force_indoor_ratio" in options:
        assert config.force_indoor_ratio == options["force_indoor_ratio"]


@pytest.mark.parametrize(
    "attribute", ["enable_ue_mobility_wraparound", "enable_st_mobility_wraparound"]
)
def test_wraparound_mobility_flags_require_binary_values(attribute: str) -> None:
    """Wrap-around controls reject invalid values before channel setup."""
    import gpu3gppchan

    config = gpu3gppchan.SystemLevelConfig()
    for value in (0, 1):
        setattr(config, attribute, value)
        assert getattr(config, attribute) == value

    for value in (-1, 2, 255):
        with pytest.raises(ValueError, match=rf"{attribute} must be 0 or 1"):
            setattr(config, attribute, value)


@REQUIRES_GPU
def test_fading_channel_tdl_run() -> None:
    import cupy as cp

    from gpu3gppchan import FadingChannel, TdlChannelConfig

    config = TdlChannelConfig(
        delay_profile="A", delay_spread=30.0, n_bs_ant=1, n_ue_ant=1
    )
    # Defaults: n_sc=3276, n_fft=4096, numerology=1, n_symbol_slot=14.
    chan = FadingChannel(channel_config=config)

    # freq_in shape: (n_cell, n_ue, n_tx_ant, n_symbol, n_sc)
    tx = cp.ones((1, 1, 1, 14, 3276), dtype=cp.complex64)
    rx = chan.run(freq_in=tx, tti_idx=0, snr_db=20.0)

    # DL output: (n_cell, n_ue, n_ue_ant, n_symbol, n_sc)
    assert rx.shape == (1, 1, 1, 14, 3276)
    assert bool(cp.all(cp.isfinite(rx)))


@REQUIRES_GPU
@pytest.mark.parametrize("scenario_name,isd", [
    ("UMa", -1.0), ("UMa", 200.0),
    ("UMi", -1.0), ("UMi", 500.0),
    ("RMa", 1732.0), ("RMa", 3500.0), ("RMa", 5000.0),
])
def test_statistical_channel_minimal_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str], scenario_name: str, isd: float,
) -> None:
    import h5py
    import gpu3gppchan as chan

    sim_cfg = chan.SimConfig(
        center_freq_hz=3.5e9, bandwidth_hz=100e6, run_mode=0
    )
    # This minimal smoke test supplies no external CIR/CFR buffers, so retain
    # CIR internally rather than selecting the caller-buffer mode.
    sim_cfg.internal_memory_mode = 1
    # RMA's large correlation grids make full GPU convolution expensive.
    # Check the shared topology/warning/mobility behavior on the CPU backend.
    sim_cfg.cpu_only_mode = 1 if scenario_name == "RMa" else 0
    sys_cfg = chan.SystemLevelConfig(
        scenario=getattr(chan.Scenario, scenario_name),
        isd=isd,
        n_site=1,
        n_sector_per_site=1,
        n_ut=1,
    )
    nominal_isds = {"UMa": (500.0,), "UMi": (200.0,), "RMa": (1732.0, 5000.0)}
    nominal_isd = nominal_isds[scenario_name][0]
    expected_isd = nominal_isd if isd == -1.0 else isd
    is_rma = scenario_name == "RMa"
    if is_rma:
        sys_cfg.enable_ue_mobility_wraparound = 1
    initial_x = 0.0 if is_rma else 100.0
    initial_y = 0.49 * expected_isd if is_rma else 0.0
    velocity_y = 0.02 * expected_isd if is_rma else 0.0

    link_cfg = chan.LinkLevelConfig(
        fast_fading_type=1, delay_profile="A", delay_spread=30.0
    )

    bs_panel = chan.AntPanelConfig(
        n_ant=1,
        ant_size=[1, 1, 1, 1, 1],
        ant_spacing=[0.0, 0.0, 0.5, 0.5],
        ant_polar_angles=[0.0, 0.0],
        ant_model=0,
    )
    ut_panel = chan.AntPanelConfig(
        n_ant=1,
        ant_size=[1, 1, 1, 1, 1],
        ant_spacing=[0.0, 0.0, 0.5, 0.5],
        ant_polar_angles=[0.0, 0.0],
        ant_model=0,
    )
    cell = chan.CellParam(
        0, 0, chan.Coordinate(0.0, 0.0, 35.0 if is_rma else 25.0), 0, [0.0, 0.0, 0.0]
    )
    ut = chan.UtParamCfg(
        0,
        chan.Coordinate(initial_x, initial_y, 1.5),
        1,
        1,
        [0.0, 0.0, 0.0],
        [0.0, velocity_y, 0.0],
        chan.UeType.TERRESTRIAL,
    )
    external_cfg = chan.ExternalConfig()
    external_cfg.cell_config = [cell]
    external_cfg.ut_config = [ut]
    external_cfg.ant_panel_config = [bs_panel, ut_panel]

    model = chan.StatisticalChannel(
        sim_config=sim_cfg,
        system_level_config=sys_cfg,
        link_level_config=link_cfg,
        external_config=external_cfg,
    )

    warning_prefix = f"WARNING: {scenario_name.upper()} ISD"
    stderr = capfd.readouterr().err
    if expected_isd in nominal_isds[scenario_name]:
        assert warning_prefix not in stderr
    else:
        assert f"{warning_prefix} {expected_isd:.1f} m" in stderr
        if is_rma:
            assert "nominal 3GPP values of 1732 or 5000 m" in stderr
        else:
            assert f"nominal 3GPP value of {nominal_isd:.0f} m" in stderr

    with pytest.raises(
        RuntimeError, match=r"link parameters are unavailable; call run\(\) first"
    ):
        model.get_link_params_host()
    with pytest.raises(
        RuntimeError, match=r"cluster parameters are unavailable; call run\(\) first"
    ):
        model.get_cluster_params_host()
    with pytest.raises(
        RuntimeError, match=r"mobility snapshots are unavailable; call run\(\) first"
    ):
        model.get_ut_mobility_snapshots()

    # Exercises installed wheel only; no imports from repository test helpers.
    model.run(ref_time=0.0)

    mobility = model.get_ut_mobility_snapshots()
    assert len(mobility) == 1
    assert mobility[0].uid == 0
    assert mobility[0].loc.x == pytest.approx(initial_x)
    assert mobility[0].loc.y == pytest.approx(initial_y)
    assert mobility[0].loc.z == pytest.approx(1.5)
    assert mobility[0].velocity == pytest.approx([0.0, velocity_y, 0.0])
    assert mobility[0].wrapped_this_run == 0

    links = model.get_link_params_host()
    assert len(links) == 1
    assert links[0].d2d == pytest.approx(initial_y if is_rma else initial_x)
    assert all(math.isfinite(value) for value in (links[0].d3d, links[0].pathloss))

    clusters = model.get_cluster_params_host()
    assert len(clusters) == 1
    assert clusters[0].nCluster > 0
    assert clusters[0].nRayPerCluster > 0
    assert len(clusters[0].delays) == clusters[0].nCluster
    assert len(clusters[0].powers) == clusters[0].nCluster
    assert (
        len(clusters[0].xpr)
        == clusters[0].nCluster * clusters[0].nRayPerCluster
    )

    # The native library writes HDF5 with its own copy of HDF5 while h5py uses
    # another; both must work side by side in one process.
    monkeypatch.chdir(tmp_path)
    model._impl.save_sls_chan_to_h5_file("_smoke")
    h5_files = list(tmp_path.glob("slsChanData_*_smoke_seed*.h5"))
    assert len(h5_files) == 1
    with h5py.File(h5_files[0], "r") as h5_file:
        assert "topology" in h5_file
        assert float(h5_file["topology/ISD"][()]) == expected_isd

    if is_rma:
        model.run(ref_time=1.0)
        wrapped = model.get_ut_mobility_snapshots()[0]
        assert wrapped.wrapped_this_run == 1
        assert wrapped.loc.y == pytest.approx(-0.49 * expected_isd, abs=1e-3)
        assert model.get_link_params_host()[0].d2d == pytest.approx(0.49 * expected_isd)

    model.reset()
    with pytest.raises(
        RuntimeError, match=r"link parameters are unavailable; call run\(\) first"
    ):
        model.get_link_params_host()
    with pytest.raises(
        RuntimeError, match=r"cluster parameters are unavailable; call run\(\) first"
    ):
        model.get_cluster_params_host()
    with pytest.raises(
        RuntimeError, match=r"mobility snapshots are unavailable; call run\(\) first"
    ):
        model.get_ut_mobility_snapshots()

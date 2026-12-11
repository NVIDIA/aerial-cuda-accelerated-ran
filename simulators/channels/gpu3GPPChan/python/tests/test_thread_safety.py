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

"""Regressions for configuration aliases, shared HDF5, and retained GPU output."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import sysconfig
import threading

import pytest
import gpu3gppchan as chan


@pytest.mark.parametrize("kind, field", [
    ("CellParam", "loc"), ("UtParamCfg", "loc"), ("StParam", "loc"),
    ("SpstParam", "loc_in_st_lcs"),
])
def test_nested_coordinates_are_detached(kind: str, field: str) -> None:
    parent = getattr(chan, kind)()
    setattr(parent, field, chan.Coordinate(1.0, 2.0, 3.0))
    loc = getattr(parent, field)
    loc.x = 9.0
    assert getattr(parent, field).x == 1.0
    setattr(parent, field, loc)
    assert getattr(parent, field).x == 9.0


def test_external_configuration_entries_are_detached() -> None:
    cell = chan.CellParam()
    cell.loc = chan.Coordinate(1.0, 2.0, 3.0)
    external = chan.ExternalConfig()
    external.cell_config = [cell]
    cell.loc = chan.Coordinate(9.0, 9.0, 9.0)
    entry = external.cell_config[0]
    assert entry.loc.x == 1.0
    entry.loc = chan.Coordinate(8.0, 8.0, 8.0)
    assert external.cell_config[0].loc.x == 1.0


def test_concurrent_configuration_snapshots() -> None:
    parent = chan.CellParam()
    parent.loc = chan.Coordinate(0.0, 0.0, 0.0)
    panel = chan.AntPanelConfig()
    panel.ant_theta = [0.0] * 181
    start = threading.Barrier(3)

    def write() -> None:
        start.wait()
        for i in range(2000):
            parent.loc = chan.Coordinate(float(i), float(i), float(i))
            panel.ant_theta = [float(i)] * 181

    def read() -> None:
        start.wait()
        for _ in range(2000):
            external = chan.ExternalConfig([parent], [], [panel])
            loc = external.cell_config[0].loc
            assert loc.x == loc.y == loc.z
            for pattern in (panel.ant_theta, external.ant_panel_config[0].ant_theta):
                assert len(set(pattern)) == 1

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(write), pool.submit(read), pool.submit(read)]
        for future in futures:
            future.result(timeout=120)


def _minimal_model() -> chan.StatisticalChannel:
    sim_cfg = chan.SimConfig(
        center_freq_hz=3.5e9, bandwidth_hz=100e6, run_mode=0
    )
    # This minimal smoke test supplies no external CIR/CFR buffers, so retain
    # CIR internally rather than selecting the caller-buffer mode.
    sim_cfg.internal_memory_mode = 1
    sys_cfg = chan.SystemLevelConfig(
        scenario=chan.Scenario.UMa,
        n_site=1,
        n_sector_per_site=1,
        n_ut=1,
    )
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
        0, 0, chan.Coordinate(0.0, 0.0, 25.0), 0, [0.0, 0.0, 0.0]
    )
    ut = chan.UtParamCfg(
        0,
        chan.Coordinate(100.0, 0.0, 1.5),
        1,
        1,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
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

    model.run(ref_time=0.0)
    return model


def test_concurrent_native_hdf5_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import h5py

    # Build each GPU model on the main thread, then stress HDF5 across models.
    models = [_minimal_model() for _ in range(3)]
    monkeypatch.chdir(tmp_path)
    start = threading.Barrier(len(models))

    def export(index: int) -> None:
        start.wait()
        for iteration in range(8):
            ending = f"_thread{index}_iteration{iteration}"
            models[index]._impl.save_sls_chan_to_h5_file(ending)

    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        futures = [pool.submit(export, i) for i in range(len(models))]
        for future in futures:
            future.result(timeout=120)
    files = list(tmp_path.glob("*.h5"))
    assert len(files) == len(models) * 8
    for path in files:
        with h5py.File(path, "r") as handle:
            assert "topology" in handle


@pytest.mark.skipif(not sysconfig.get_config_var("Py_GIL_DISABLED"),
                    reason="ordinary Python deliberately retains zero-copy views")
@pytest.mark.parametrize("kind", ["ofdm", "tdl", "cdl"])
def test_retained_gpu_output_survives_concurrent_run(kind: str) -> None:
    import cupy as cp
    import numpy as np
    from gpu3gppchan.cuda_utils import CudaStream

    assert not sys._is_gil_enabled()
    stream = CudaStream()
    if kind == "ofdm":
        config = chan.CarrierParams()
        size = config.n_bs_layer * config.n_symbol_slot * config.n_sc
        ones = np.ones(size, dtype=np.complex64)
        zeros = np.zeros_like(ones)
        model = chan.OfdmModulate(config, ones, stream)
        model.run()
        retained = cp.asarray(model.get_time_data_out())

        def update() -> None:
            cp.cuda.Device(0).use()
            for _ in range(12):
                model.run(zeros)
    else:
        config = (chan.TdlChannelConfig(n_bs_ant=1, n_ue_ant=1) if kind == "tdl"
                  else chan.CdlChannelConfig(bs_ant_size=(1, 1, 1, 1, 1),
                                             ue_ant_size=(1, 1, 1, 1, 1)))
        model = chan.FadingChannel(
            channel_config=config,
            cuda_stream=stream, disable_noise=True,
        )
        ones = cp.ones((1, 1, 1, 14, 3276), dtype=cp.complex64)
        zeros = cp.zeros_like(ones)
        model.run(freq_in=ones, tti_idx=0, snr_db=20.0)
        retained = cp.asarray(model._channel.get_rx_signal_out_array())
        zero_input = chan.CudaArrayComplexFloat(zeros)
        stream.synchronize()

        def update() -> None:
            cp.cuda.Device(0).use()
            for iteration in range(12):
                model._channel.run(zero_input, float(iteration + 1) * 0.0005)
            stream.synchronize()

    before = retained.copy()
    cp.cuda.get_current_stream().synchronize()
    assert bool(cp.any(cp.abs(before) > 0))
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(update)
        for _ in range(12):
            cp.testing.assert_array_equal(retained, before)
        future.result(timeout=120)
    cp.testing.assert_array_equal(retained, before)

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


from __future__ import annotations

import importlib.util

import pytest
import torch

import aerial_sls as sls
from aerial_sls import Simulation
from aerial_sls.api.sim_config import SimConfig
from aerial_sls.engine import run_attached_simulation
from aerial_sls.runtime import RuntimeContext

cu3 = importlib.util.find_spec("gpu3gppchan") is not None
gpu = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not (cu3 and gpu), reason="needs CUDA + gpu3gppchan")


def _sim(freq_granularity: str, rbs_per_prbg: int | None = None) -> Simulation:
    sc = sls.Scene(num_tiers=0, num_ues_cell=10)
    sc.drop_ues(seed=42)
    channel = sls.Channel(backend="gpu3gpp", freq_granularity=freq_granularity)
    if rbs_per_prbg is not None:
        channel = sls.Channel(
            backend="gpu3gpp", freq_granularity=freq_granularity, rbs_per_prbg=rbs_per_prbg
        )
    sim = sls.Simulation(sc, runtime=RuntimeContext(device="cuda"), channel=channel)
    sim.gen_drop(seed=0)
    assert sim.drop is not None
    return sim


def _h_ue0(sim: Simulation) -> torch.Tensor:
    """Regenerate UE 0 when ``drop.H`` is not retained."""
    assert sim.drop is not None
    assert sim._channel_model is not None
    return sim._channel_model.gen_slot(sim.drop.states, 1)[0]


def test_prbg_channel_shape() -> None:
    sim = _sim("prbg")
    p = sim.build_params()
    H = _h_ue0(sim)  # (num_cells, n_freq, num_rx, num_tx)
    assert H.shape[0] == p.num_cells
    assert H.shape[1] == p.n_freq == p.num_prbgs  # 16
    assert H.shape[2] == p.num_rx and H.shape[3] == p.num_tx
    assert torch.isfinite(H).all()
    assert H.abs().sum() > 0


def test_prbg_runs_two_slots() -> None:
    sim = _sim("prbg")
    res = sim.run(num_slots=2)
    assert torch.isfinite(res.user_tbs).all()
    assert res.user_tbs.sum() >= 0


def test_prbg_uplink_internal_run() -> None:
    sim = sls.Simulation(
        runtime=RuntimeContext(device="cuda"),
        scene=sls.Scene(num_tiers=0, num_ues_cell=2),
        channel=sls.Channel(backend="gpu3gpp", freq_granularity="prbg"),
        csi=sls.Csi(type="srs"),
        sim=SimConfig(duplex="FDD", direction="ul"),
    )

    sim.gen_drop(seed=0)
    assert sim.drop is not None

    assert sim.drop.tx_powers_ul is not None
    assert sim.drop.tx_powers_ul.device is not None
    assert sim.drop.tx_powers_ul.device.type == "cuda"
    assert sim.drop.r_cov_ul is not None
    assert torch.isfinite(sim.drop.r_cov_ul).all()
    assert sim._channel_model is not None
    results = run_attached_simulation(
        sim.build_params(num_slots=1),
        sim.drop,
        sim._channel_model,
        generator=sim._generator,
        seed=sim._seed,
    )
    assert results.uplink is not None


def test_prb_channel_shape() -> None:
    sim = _sim("prb")
    p = sim.build_params()
    H = _h_ue0(sim)  # (num_cells, n_freq, num_rx, num_tx)
    assert H.shape[0] == p.num_cells
    assert H.shape[1] == p.n_freq == p.max_rbs_scheduled  # 256
    assert H.shape[2] == p.num_rx and H.shape[3] == p.num_tx
    assert torch.isfinite(H).all()
    assert H.abs().sum() > 0


def test_prb_runs_two_slots() -> None:
    sim = _sim("prb")
    res = sim.run(num_slots=2)
    assert torch.isfinite(res.user_tbs).all()
    assert res.user_tbs.sum() >= 0


def test_prbg_custom_rbs_per_prbg() -> None:
    """Custom rbs_per_prbg=4 triggers off > 0 (centred-slice path) for prbg mode."""

    sc = sls.Scene(num_tiers=0, num_ues_cell=10)
    sc.drop_ues(seed=42)
    sim = sls.Simulation(
        runtime=RuntimeContext(device="cuda"),
        scene=sc,
        channel=sls.Channel(backend="gpu3gpp", freq_granularity="prbg", rbs_per_prbg=4),
    )
    sim.gen_drop(seed=0)
    assert sim.drop is not None
    p = sim.build_params()
    H = _h_ue0(sim)  # (num_cells, n_freq, num_rx, num_tx)
    # rbs_per_prbg=4 -> each PRBG spans 4 subcarriers*... in frequency;
    # n_freq = 4 * num_prbgs (each allocation = 1 PRB = 1 PRBG slot)
    assert H.shape[1] == p.n_freq == 4 * p.num_prbgs
    assert torch.isfinite(H).all()
    assert H.abs().sum() > 0
    res = sim.run(num_slots=2)
    assert torch.isfinite(res.user_tbs).all()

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

"""End-to-end determinism + native backend H contract — characterization tests."""

from __future__ import annotations

import torch

import aerial_sls as sls
from _sim_params import sim_params
from aerial_sls import RuntimeContext
from aerial_sls.channel.backend import get_channel_backend
from aerial_sls.geometry.sites import place_base_station_sites
from aerial_sls.geometry.ue import place_user_equipment
from aerial_sls.loader import load_blocks
from aerial_sls.shared.math import make_generator


def _run(seed: int) -> sls.SimResults:
    blocks, sim_cfg, _ = load_blocks(
        None,
        overrides={
            # gpu3gppchan's CUDA CFR is not bit-reproducible, so "auto" would make this GPU-flaky.
            "channel.backend": "native",
            "scene.num_tiers": 0,
            "scene.num_ues_cell": 2,
            "simulation.num_slots": 3,
            "simulation.seed": seed,
        },
    )
    sim = sls.Simulation(**blocks, sim=sim_cfg, runtime=RuntimeContext(device="cpu"))
    sim.gen_drop(seed=seed)
    return sim.run(num_slots=sim_cfg.num_slots)


def test_same_seed_identical_outputs() -> None:
    a, b = _run(123), _run(123)
    assert torch.equal(a.user_tbs, b.user_tbs)
    assert a.cell_tbs is not None and b.cell_tbs is not None
    assert torch.equal(a.cell_tbs, b.cell_tbs)
    assert a.serving_cell is not None and b.serving_cell is not None
    assert torch.equal(a.serving_cell, b.serving_cell)


def test_different_seed_differs() -> None:
    assert not torch.equal(_run(123).user_tbs, _run(456).user_tbs)


def test_native_backend_h_shape_and_dtype() -> None:
    p = sim_params(num_tiers=0, num_ues_cell=1, build_codebook=False, build_phy=False)
    g = make_generator(1)
    bs = place_base_station_sites(p.num_tiers, p.isd)
    model = get_channel_backend("native").make_channel_model(p)
    drop = model.gen_drop(
        place_user_equipment(p, bs, generator=g), bs, generator=g, keep_channel=True
    )
    h0 = drop.H[0]
    assert h0.shape == (p.num_cells, p.size_fft, p.num_rx, p.num_tx)
    assert h0.dtype == torch.complex64

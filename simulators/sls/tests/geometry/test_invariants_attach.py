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

"""Attach geometry invariants — characterization tests on a real native drop."""

from __future__ import annotations

import torch

from _sim_params import sim_params
from aerial_sls.channel.backend import get_channel_backend
from aerial_sls.channel.model import ChannelDrop
from aerial_sls.geometry.sites import place_base_station_sites
from aerial_sls.geometry.ue import place_user_equipment
from aerial_sls.shared.math import make_generator
from aerial_sls.sim_params import SimParams


def _drop() -> tuple[SimParams, ChannelDrop]:
    p = sim_params(num_tiers=1, num_ues_cell=3, build_codebook=False, build_phy=False, bw_dl_mhz=10)
    g = make_generator(7)
    bs = place_base_station_sites(p.num_tiers, p.isd)
    model = get_channel_backend("native").make_channel_model(p)
    placement = place_user_equipment(p, bs, generator=g)
    return p, model.gen_drop(placement, bs, generator=g, keep_channel=True)


def test_sinr_le_snr_and_sir() -> None:
    _, drop = _drop()
    tol = 1e-6
    assert bool((drop.geometry_sinr <= drop.geometry_snr + tol).all())
    assert bool((drop.geometry_sinr <= drop.geometry_sir + tol).all())


def test_serving_cell_not_in_strong_interferers() -> None:
    _, drop = _drop()
    for ue in range(len(drop.strong_interferers)):
        sc = int(drop.serving_cell[ue])
        assert sc not in drop.strong_interferers[ue].tolist()


def test_serving_cell_is_coupling_loss_argmax() -> None:
    p, drop = _drop()
    num_tx, num_rx = p.num_tx, p.num_rx
    for ue in range(p.num_ues):
        H_ue = drop.H[ue][:, p.subcarrier_inds]
        pow_ch = (H_ue.abs() ** 2).sum(dim=(1, 2, 3)) / (num_tx * num_rx)
        coupling = drop.prop_loss[:, ue] + 10.0 * torch.log10(pow_ch)
        assert int(drop.serving_cell[ue]) == int(torch.argmax(coupling))

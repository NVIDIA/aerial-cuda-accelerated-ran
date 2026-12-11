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

"""Simulation accepts a Phy block and a SimConfig; build_params is used."""

from __future__ import annotations

import pytest

import aerial_sls as sls
from aerial_sls import RuntimeContext
from aerial_sls.sim_params import SimParams as Owned


def test_simulation_takes_phy_and_simconfig() -> None:
    sim = sls.Simulation(
        sls.Scene(num_tiers=0, num_ues_cell=1),
        phy=sls.Phy(bandwidth_mhz=100),
        sim=sls.SimConfig(num_slots=3),
        runtime=RuntimeContext(device="cpu"),
    )
    p = sim.build_params()
    assert p.num_cells == 3
    assert p.size_fft == 4096


@pytest.mark.parametrize("threads", [None, 2])
def test_receiver_thread_selection_reaches_runtime_params(threads: int | None) -> None:
    phy = sls.Phy() if threads is None else sls.Phy(receiver_num_threads=threads)
    simulation = sls.Simulation(phy=phy, runtime=RuntimeContext(device="cpu"))

    assert simulation.build_params(num_slots=1).receiver_num_threads == (threads or 0)


def test_sim_params_is_built_through_simulation() -> None:
    assert sls.SimParams is Owned
    assert isinstance(
        sls.Simulation(runtime=RuntimeContext(device="cpu")).build_params(num_slots=1), Owned
    )
    assert not hasattr(sls, "build_params")

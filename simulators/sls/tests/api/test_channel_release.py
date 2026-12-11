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

import matplotlib

from aerial_sls import RuntimeContext
from aerial_sls.api.simulation import Simulation

matplotlib.use("Agg")

import pytest

import aerial_sls as sls


@pytest.fixture
def sim() -> Simulation:
    scene = sls.Scene(num_tiers=0, num_ues_cell=2)
    scene.drop_ues(seed=0)
    s = sls.Simulation(scene, runtime=RuntimeContext(device="cpu"))
    s.gen_drop(seed=0)
    return s


def test_run_releases_the_channel(sim: Simulation) -> None:
    sim.run(num_slots=2)
    assert sim.drop is not None
    assert len(sim.drop.H) == 0


def test_run_twice_after_release(sim: Simulation) -> None:
    # The first run empties drop.H; the second must warm up off the chunk stream.
    sim.run(num_slots=2)
    assert sim.run(num_slots=2) is not None


def test_plots_work_before_and_after_a_run(sim: Simulation) -> None:
    assert sim.plot_channel_drop(ue_id=0) is not None
    assert sim.plot_channel_slot(ue_id=0, slot=2) is not None
    sim.run(num_slots=2)
    assert sim.plot_channel_drop(ue_id=0) is not None
    assert sim.plot_channel_slot(ue_id=0, slot=2) is not None


def test_repr_after_release(sim: Simulation) -> None:
    sim.run(num_slots=2)
    assert "released" in repr(sim.drop)

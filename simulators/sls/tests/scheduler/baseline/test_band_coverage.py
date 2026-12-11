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

"""Every scheduler covers the band by one rule, derived from the band itself.

``SchedulerModel.num_prbgs`` selects the allocation count, and
``max_rbs_scheduled`` is the number of physical PRBs that the grid tiles.
"""

from __future__ import annotations

import pytest

from aerial_sls import Channel, Csi, Harq, Phy, Scene, Scheduler, Traffic
from aerial_sls.api._params_builder import _max_rbs_for, build_params
from aerial_sls.scheduler.model import SchedulerModel
from aerial_sls.sim_params import SimParams


def _params(
    algorithm: str, *, bandwidth_mhz: int = 100, allocation_size_rbs: int = 16
) -> SimParams:
    return build_params(
        scene=Scene(num_tiers=0, num_ues_cell=2),
        channel=Channel(model="UMa"),
        csi=Csi(),
        harq=Harq(),
        scheduler=Scheduler(algorithm=algorithm, allocation_size_rbs=allocation_size_rbs),
        traffic=Traffic(),
        phy=Phy(bandwidth_mhz=bandwidth_mhz),
        duplex="FDD",
        direction="dl",
        num_slots=1,
        tdd_pattern="",
        build_codebook=False,
        build_phy=False,
    )


def test_every_algorithm_gets_the_same_geometry() -> None:
    """The point of the change: no algorithm-dependent band coverage."""
    greedy = _params("greedy")
    baseline = _params("baseline")

    for params in (greedy, baseline):
        assert (params.max_rbs_allowed, params.max_rbs_scheduled) == (273, 272)
        assert params.num_prbgs == 17

    assert greedy.n_freq == baseline.n_freq


def test_the_two_derived_totals_cannot_disagree() -> None:
    """What the pinned table allowed to drift apart.

    A pinned ``max_rbs_scheduled`` need not be a multiple of the allocation
    size, and then ``sched_alloc_size`` and ``scaling_ratio_scheduler`` were
    computed from a total the grid never covered. At 10 MHz the pin claimed 24
    scheduled RBs while tiling 16, so the correction factor read 1.0.
    """
    for bandwidth in (10, 20, 50, 100):
        params = _params("baseline", bandwidth_mhz=bandwidth)
        size = params.scheduler_allocation_size_rbs

        assert params.sched_alloc_size == size
        assert params.max_rbs_scheduled == params.num_prbgs * size
        assert params.scaling_ratio_scheduler == pytest.approx(
            params.max_rbs_allowed / params.max_rbs_scheduled
        )


def test_the_rule_lives_on_the_scheduler_base_class() -> None:
    """So a new policy inherits it rather than reimplementing the arithmetic."""
    assert SchedulerModel.num_prbgs(273, 16) == 17
    assert SchedulerModel.num_prbgs(273, 4) == 68
    assert _max_rbs_for(100, 16) == (273, 272)
    assert _max_rbs_for(100, 4) == (273, 272)

    with pytest.raises(ValueError, match="allocation_size_rbs must be >= 1"):
        SchedulerModel.num_prbgs(273, 0)


def test_a_finer_grid_reaches_the_last_rb() -> None:
    """273 = 3*7*13, so only a 1-, 3-, 7- or 13-RB grid covers the band exactly."""
    exact = _params("baseline", allocation_size_rbs=3)

    assert exact.max_rbs_scheduled == 273
    assert exact.num_prbgs == 91
    assert exact.scaling_ratio_scheduler == 1.0

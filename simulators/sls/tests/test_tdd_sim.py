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

from typing import Literal

import pytest
import torch

from _sim_params import sim_params
from aerial_sls.results import SimResults
from aerial_sls.sim_params import SimParams


def test_tdd_slot_struct_absent_when_fdd() -> None:
    p = sim_params()
    assert p.tdd_slot_struct == []


def test_tdd_slot_struct_pattern() -> None:
    p = sim_params(simulation_mode=4, tdd_pattern="DDDDDDDSUU")
    expected = [1, 1, 1, 1, 1, 1, 1, 3, 2, 2]
    assert p.tdd_slot_struct == expected


def test_tdd_invalid_pattern_raises() -> None:
    with pytest.raises(ValueError, match="tdd_pattern"):
        sim_params(simulation_mode=4, tdd_pattern="DDDXX")


def _tdd_p(mode: int = 4) -> SimParams:
    if mode == 1:
        return sim_params(num_tiers=0, num_ues_cell=2, num_slots=20)
    return sim_params(
        num_tiers=0,
        num_ues_cell=2,
        num_slots=20,
        simulation_mode=mode,
        tdd_pattern="DDDDDDDSUU",
    )


def test_tdd_sim_results_throughput() -> None:
    n_trials, nu, nc = 2, 5, 3
    with pytest.raises(ValueError, match="mixed TDD aggregates"):
        SimResults(
            user_tbs=torch.zeros(n_trials, nu),
            cell_tbs=torch.zeros(n_trials, nc),
            num_layers=torch.zeros(n_trials, nc),
            num_ues=torch.zeros(n_trials, nc),
            serving_cell=torch.zeros(n_trials, nu, dtype=torch.long),
            ru_factor=None,
            slot_duration=5e-4,
            num_slots=20,
            num_dl_slots=14,
            num_ul_slots=4,
            slot_types=tuple("DDDDDDDSUU" * 2),
        )


@pytest.mark.parametrize("num_slots", [20, 23])
@pytest.mark.parametrize("direction", ["dl", "ul"])
def test_legacy_tdd_results_preserve_directional_time_and_throughput(
    num_slots: int, direction: Literal["dl", "ul"]
) -> None:
    pattern = "DDDDDDDSUU"
    slot_types = tuple(pattern[slot % len(pattern)] for slot in range(num_slots))
    r = SimResults(
        user_tbs=torch.tensor([[30.0, 50.0]]),
        cell_tbs=torch.tensor([[80.0]]),
        num_layers=torch.zeros(1, 1),
        num_ues=torch.zeros(1, 1),
        serving_cell=torch.zeros(1, 2, dtype=torch.long),
        ru_factor=None,
        slot_duration=5e-4,
        num_slots=num_slots,
        num_dl_slots=slot_types.count("D") if direction == "dl" else 0,
        num_ul_slots=slot_types.count("U") if direction == "ul" else 0,
        slot_types=slot_types,
        direction=direction,
    )

    assert r.slot_types == slot_types
    assert r.direction == direction
    assert r.num_active_slots == slot_types.count("D" if direction == "dl" else "U")
    elapsed = num_slots * 5e-4
    assert r.ue_throughput().tolist() == pytest.approx([30.0 / elapsed, 50.0 / elapsed])
    assert r.cell_throughput().item() == pytest.approx(80.0 / elapsed)
    assert float(r.total_time) == pytest.approx(num_slots * 5e-4)

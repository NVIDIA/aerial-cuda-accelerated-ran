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

"""RAT 0 snapshot: greedy KPIs and per-PRBG pairing must not move.

Snapshot with perfect feedback, centred frequencies and total-cell downlink power.
``test_scheduler_runtime.py`` pins
delivered TBS and PF weights on a two-UE-per-cell scene; this pins what that
leaves free -- per-PRBG MU group sizes, per-PRBG layer counts, and per-UE PRBG
counts -- on a scene dense enough for greedy to pair. This snapshot uses the
shared 500 m / 6-degree UMa beta calibration with an explicit 200 m scene.
Regenerate only for deliberate scheduler or PHY calibration changes, never
to make an unexplained diff go away.
"""

from __future__ import annotations

import torch

import aerial_sls as sls
from aerial_sls.results import SimResults

NUM_UES_CELL = 4
NUM_SLOTS = 2
NUM_CELLS = 3
NUM_UES = NUM_CELLS * NUM_UES_CELL
NUM_ALLOCATIONS = 17

_USER_TBS = [1147008.0, 311368.0, 934480.0, 1130920.0, 483440.0, 590264.0, 0.0, 0.0, 98376.0, 0.0,
 0.0, 590072.0]  # fmt: skip

_CELL_TBS = [1606504.0, 1605904.0, 569608.0, 815464.0, 213176.0, 475272.0]  # fmt: skip

_NUM_UES_PER_ALLOCATION = [3.0, 3.0, 4.0, 2.0, 3.0, 3.0, 3.0, 3.0, 1.0, 2.0, 3.0, 3.0, 3.0, 3.0, 4.0, 1.0, 3.0, 3.0,
 3.0, 3.0, 1.0, 2.0, 3.0, 2.0, 3.0, 3.0, 4.0, 4.0, 4.0, 4.0, 3.0, 3.0, 1.0, 2.0, 3.0, 3.0,
 3.0, 3.0, 4.0, 1.0, 4.0, 4.0, 3.0, 3.0, 1.0, 1.0, 3.0, 3.0, 3.0, 3.0, 4.0, 4.0, 4.0, 4.0,
 3.0, 3.0, 2.0, 3.0, 4.0, 3.0, 2.0, 3.0, 4.0, 4.0, 3.0, 3.0, 3.0, 3.0, 1.0, 4.0, 4.0, 3.0,
 3.0, 3.0, 4.0, 1.0, 4.0, 4.0, 3.0, 3.0, 1.0, 4.0, 4.0, 3.0, 3.0, 3.0, 4.0, 2.0, 4.0, 4.0,
 3.0, 3.0, 2.0, 4.0, 4.0, 3.0, 3.0, 3.0, 4.0, 3.0, 3.0, 3.0]  # fmt: skip

_NUM_LAYERS_PER_ALLOCATION = [6.0, 6.0, 8.0, 4.0, 6.0, 6.0, 6.0, 6.0, 2.0, 4.0, 6.0, 6.0, 6.0, 6.0, 8.0, 2.0, 6.0, 6.0,
 6.0, 6.0, 2.0, 4.0, 6.0, 4.0, 6.0, 6.0, 8.0, 8.0, 8.0, 8.0, 6.0, 6.0, 2.0, 4.0, 6.0, 6.0,
 6.0, 6.0, 8.0, 2.0, 8.0, 8.0, 6.0, 6.0, 2.0, 2.0, 6.0, 6.0, 6.0, 6.0, 8.0, 8.0, 8.0, 8.0,
 6.0, 6.0, 4.0, 6.0, 8.0, 6.0, 4.0, 6.0, 8.0, 8.0, 6.0, 6.0, 6.0, 6.0, 2.0, 8.0, 8.0, 6.0,
 6.0, 6.0, 8.0, 2.0, 8.0, 8.0, 6.0, 6.0, 2.0, 8.0, 8.0, 6.0, 6.0, 6.0, 8.0, 4.0, 8.0, 8.0,
 6.0, 6.0, 4.0, 8.0, 8.0, 6.0, 6.0, 6.0, 8.0, 6.0, 6.0, 6.0]  # fmt: skip

_UE_SCHED_PRBGS = [17.0, 17.0, 8.0, 11.0, 16.0, 17.0, 17.0, 17.0, 10.0, 9.0, 10.0, 8.0, 9.0, 10.0, 9.0, 6.0,
 13.0, 8.0, 17.0, 16.0, 17.0, 16.0, 13.0, 15.0]  # fmt: skip

# The float64 scheduler history retains the 0.001 initial PF accumulator exactly.
_PF_WEIGHTS = [573504.001, 860256.001, 184424.001, 340108.001, 475584.001, 705032.0009999999,
 557416.001, 844168.001, 241720.001, 362580.001, 327888.001, 459076.001, 303240.001,
 471228.001, 303240.001, 403644.001, 196776.001, 245964.001, 557416.001, 827804.001,
 573504.001, 835824.001, 213176.001, 401624.001]  # fmt: skip


def _expected(
    values: list[float], shape: tuple[int, ...], dtype: torch.dtype = torch.float64
) -> torch.Tensor:
    return torch.tensor(values, dtype=dtype, device="cpu").reshape(shape)


def _run_greedy() -> SimResults:
    scene = sls.Scene(num_tiers=0, num_ues_cell=NUM_UES_CELL, isd=200.0)
    scene.drop_ues(seed=42, runtime=sls.RuntimeContext(device="cpu", dtype=torch.float64))
    sim = sls.Simulation(
        scene,
        runtime=sls.RuntimeContext(device="cpu", dtype=torch.float64),
        channel=sls.Channel(backend="native", freq_granularity="subcarrier"),
        csi=sls.Csi(type="perfect"),
        # Explicit, so the tripwire keeps pinning greedy if the repo default moves.
        scheduler=sls.Scheduler(algorithm="greedy"),
    )
    sim.gen_drop(seed=0, skip_memory_check=True)
    return sim.run(num_slots=NUM_SLOTS, skip_memory_check=True)


def test_greedy_kpis_and_pairing_match_the_pinned_snapshot() -> None:
    result = _run_greedy()
    allocation_shape = (1, NUM_ALLOCATIONS, NUM_CELLS, NUM_SLOTS)

    assert torch.equal(result.user_tbs, _expected(_USER_TBS, (1, NUM_UES)))
    assert torch.equal(result.cell_tbs, _expected(_CELL_TBS, (1, NUM_CELLS, NUM_SLOTS)))
    assert torch.equal(result.num_ues, _expected(_NUM_UES_PER_ALLOCATION, allocation_shape))
    assert torch.equal(result.num_layers, _expected(_NUM_LAYERS_PER_ALLOCATION, allocation_shape))
    assert result.ue_sched_prbgs is not None
    assert torch.equal(result.ue_sched_prbgs, _expected(_UE_SCHED_PRBGS, (1, NUM_UES, NUM_SLOTS)))
    assert result.scheduler is not None
    assert torch.equal(
        result.scheduler.pf_weights,
        _expected(_PF_WEIGHTS, (NUM_UES, NUM_SLOTS)),
    )

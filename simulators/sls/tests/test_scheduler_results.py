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

from types import SimpleNamespace
from typing import cast

import torch

from aerial_sls import Scheduler
from aerial_sls.engine import _runtime_stats, _scheduler_stats
from aerial_sls.results import TrialStats
from aerial_sls.sim import UplinkSlotRuntime, _slot_accumulate_sched_stats
from aerial_sls.sim_params import SimParams
from aerial_sls.state import LinkState


def test_scheduler_stats_publish_final_olla_values() -> None:
    expected = torch.tensor([[0.9, 1.1], [1.2, 0.8]])
    stats = SimpleNamespace(
        pf_weights_history=torch.ones(2, 3),
        num_ues=torch.ones(1, 1, 3),
        user_tbs=torch.zeros(2),
        olla_values=expected,
        scheduler_decisions=None,
    )
    params = SimpleNamespace(
        scheduler=Scheduler(),
        sched_alloc_size=16,
        scheduler_allocation_size_rbs=16,
        max_bs_rank=8,
    )

    result = _scheduler_stats(cast(TrialStats, stats), cast(SimParams, params))

    assert result is not None
    assert torch.equal(result.olla_offset, expected)
    assert result.olla_offset.data_ptr() != expected.data_ptr()


def test_uplink_runtime_stats_preserve_final_olla_values() -> None:
    expected = torch.tensor([[0.9, 1.1], [1.2, 0.8]])
    runtime = SimpleNamespace(
        user_tbs=torch.zeros(2),
        cell_tbs=torch.zeros(1, 1),
        num_layers=torch.zeros(1, 1, 1),
        num_ues=torch.zeros(1, 1, 1),
        link=SimpleNamespace(
            pf_average_tbs=torch.zeros(2),
            olla_offsets=expected,
        ),
    )

    stats = _runtime_stats(
        cast(UplinkSlotRuntime, runtime),
        torch.zeros(2, dtype=torch.long),
        direction="ul",
        num_slots=1,
        slot_duration=0.001,
    )

    assert stats.olla_values is not None
    assert torch.equal(stats.olla_values, expected)
    assert stats.olla_values.data_ptr() != expected.data_ptr()
    assert not hasattr(stats, "feedback_occasions")


def test_dynamic_allocations_contribute_only_their_occupied_prbs_to_statistics() -> None:
    schedule = SimpleNamespace(
        served_ues=torch.tensor([[[0, 1]]]),
        rank=torch.tensor([[[[1, 2]]]]),
        prb_start=torch.tensor([[8, 28]]),
        prb_length=torch.tensor([[20, 4]]),
    )
    num_layers = torch.zeros(3, 1, 1, dtype=torch.float32)
    num_ues = torch.zeros_like(num_layers)
    utilization = torch.zeros(1, 1, dtype=torch.float32)
    scheduled_prbgs = torch.zeros(2, 1, dtype=torch.float32)

    _slot_accumulate_sched_stats(
        cast(LinkState, SimpleNamespace(schedule=schedule)),
        0,
        traffic=True,
        num_cells=1,
        num_layers=num_layers,
        num_ues_arr=num_ues,
        ru_factor=utilization,
        ue_sched_prbgs=scheduled_prbgs,
        allocation_size_rbs=16,
    )

    torch.testing.assert_close(
        num_layers[:, 0, 0], torch.tensor([0.5, 1.25, 0], dtype=torch.float32)
    )
    torch.testing.assert_close(num_ues[:, 0, 0], torch.tensor([0.5, 1, 0], dtype=torch.float32))
    torch.testing.assert_close(
        scheduled_prbgs[:, 0], torch.tensor([1.25, 0.25], dtype=torch.float32)
    )
    assert utilization.item() == 1.5

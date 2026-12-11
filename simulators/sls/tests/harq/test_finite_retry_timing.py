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

"""Deferred fixed-grid retries keep payload pending until an actual attempt."""

from __future__ import annotations

import torch

from _sim_params import sim_params
from aerial_sls.harq.fixed import commit_fixed_schedule
from aerial_sls.harq.mac import prepare_harq_for_scheduling, step_harq
from aerial_sls.harq.protocol import HarqStepInput
from aerial_sls.harq.transmission import record_transmission
from aerial_sls.state import init_link_state


def test_deferred_fixed_grid_retry_dates_follow_actual_transmissions() -> None:
    p = sim_params(num_tiers=0, num_ues_cell=1, build_codebook=False, build_phy=False)
    link = init_link_state(p, "dl")
    harq = link.harq
    record_transmission(harq, 0, 0, slot=0, rank=1, mcs=8, coded_tbs=100, payload_bits=90)
    harq.num_attempts[0, 0] = 1
    harq.retransmission_slots[0, 0] = torch.tensor([2, 6, 10, 14])
    harq.allocation_mask[0, 0, 0] = True

    prepare_harq_for_scheduling(harq, [0], 3, enabled=True)
    assert harq.due_processes[0].tolist() == [0, -1]
    commit_fixed_schedule(harq, link.schedule, slot=3, retx_delay=4, pattern=None)
    assert harq.retransmission_slots[0, 0].tolist() == [2, 6, 10, 14]
    assert int(harq.num_attempts[0, 0]) == 1
    assert int(harq.initial_slot[0, 0]) == 0

    prepare_harq_for_scheduling(harq, [0], 7, enabled=True)
    assert harq.due_processes[0].tolist() == [0, -1]
    link.schedule.served_ues[0, 0, 0] = 0
    link.schedule.served_processes[0, 0, 0] = 0
    commit_fixed_schedule(harq, link.schedule, slot=7, retx_delay=4, pattern=None)
    assert harq.retransmission_slots[0, 0].tolist() == [7, 11, 15, 19]
    outcome = HarqStepInput(
        0, 0, 1, 1, torch.ones((4, 1), dtype=p.runtime.real_dtype), 7, 90, [0], 1, 8, 100
    )
    assert step_harq(harq, [outcome], retx_delay=4, max_retrans=4) == [0]
    prepare_harq_for_scheduling(harq, [0], 10, enabled=True)
    assert harq.due_processes[0].tolist() == [-1, -1]
    prepare_harq_for_scheduling(harq, [0], 11, enabled=True)
    assert harq.due_processes[0].tolist() == [0, -1]

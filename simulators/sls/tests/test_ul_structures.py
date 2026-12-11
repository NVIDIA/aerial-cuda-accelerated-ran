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

"""Shape and initialization tests for canonical uplink state."""

import torch

from _sim_params import sim_params
from aerial_sls.sim_params import SimParams
from aerial_sls.state import EMPTY_SLOT, LinkState, init_link_state


def _state() -> tuple[SimParams, LinkState]:
    p = sim_params()
    return p, init_link_state(p, "ul")


def test_uplink_state_type_and_schedule_shape() -> None:
    p, link = _state()

    assert isinstance(link, LinkState)
    assert link.schedule.served_ues.shape == (
        p.num_cells,
        p.max_num_ues_mu_mimo,
        p.num_prbgs,
    )
    assert bool((link.schedule.served_ues == EMPTY_SLOT).all())


def test_uplink_committed_precoder_shape() -> None:
    p, link = _state()

    assert link.tx_precoder.shape == (
        p.num_cells,
        p.num_rx,
        p.max_ue_rank,
        p.sched_alloc_size,
        p.max_num_ues_mu_mimo,
        p.num_prbgs,
    )


def test_uplink_olla_and_harq_start_clean() -> None:
    _, link = _state()

    assert torch.all(link.olla_offsets == 1.0)
    assert not bool(link.harq.process_occupied.any())
    assert not bool(link.harq.allocation_mask.any())
    assert not bool(link.harq.sinr_buffer.any())

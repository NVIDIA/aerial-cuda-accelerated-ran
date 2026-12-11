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

"""Shape and initialization tests for canonical downlink state."""

from __future__ import annotations

import torch

from _sim_params import sim_params
from aerial_sls.state import EMPTY_SLOT, init_link_state

P = sim_params(build_codebook=False, build_phy=False)


def test_downlink_state_shapes_and_dtypes() -> None:
    link = init_link_state(P, "dl")

    assert link.schedule.served_ues.shape == (21, 64, 17)
    assert link.schedule.rank.shape == (21, 2, 64, 17)
    assert link.schedule.tbs.shape == (21, 2, 64, 17)
    assert link.tx_precoder.shape == (21, 64, 64, 17)
    assert link.tx_precoder.dtype == torch.complex64
    assert link.olla_offsets.shape == (210, 64)
    assert link.harq.ack_nack.shape == (210, 2, 17)
    assert link.harq.ack_nack.dtype == torch.bool


def test_downlink_harq_shapes() -> None:
    harq = init_link_state(P, "dl").harq

    assert harq.allocation_mask.shape == (210, 16, 17)
    assert harq.retransmission_slots.shape == (210, 16, 4)
    assert harq.num_attempts.shape == (210, 16)
    assert harq.sinr_cols.shape == (210, 16)
    assert not bool(harq.sinr_cols.any())


def test_downlink_state_initial_values() -> None:
    link = init_link_state(P, "dl")

    assert torch.all(link.olla_offsets == 1.0)
    assert not bool(link.harq.ack_nack.any())
    assert bool((link.schedule.served_ues == EMPTY_SLOT).all())
    assert bool((link.schedule.served_processes == EMPTY_SLOT).all())
    assert not bool(link.tx_precoder.any())

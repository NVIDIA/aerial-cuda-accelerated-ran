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

"""Uplink reception uses the common process state for retries and release."""

from __future__ import annotations

import pytest
import torch

from _sim_params import sim_params
from aerial_sls.harq.mac import step_uplink_harq
from aerial_sls.harq.transmission import transmission_identity
from aerial_sls.state import HarqState, init_link_state


def _harq() -> HarqState:
    p = sim_params(
        num_tiers=0, num_ues_cell=1, harq_mode="ir", build_codebook=False, build_phy=False
    )
    return init_link_state(p, "ul").harq


def _step(
    harq: HarqState,
    *,
    process: int | None = None,
    allocation: int = 0,
    slot: int = 0,
    nack: bool = True,
    attempts: int = 0,
    max_retrans: int = 4,
) -> float:
    return step_uplink_harq(
        harq,
        ue=0,
        process=process,
        allocation=allocation,
        slot=slot,
        rank=1,
        mcs=8,
        nack=nack,
        n_attempts=attempts,
        coded_tbs=1000,
        payload_bits=900,
        sinr=torch.ones(12, 1),
        max_retrans=max_retrans,
    )


def test_no_harq_drops_nack_without_reserving_a_process() -> None:
    harq = _harq()
    assert _step(harq, max_retrans=0) == 0
    assert not bool(harq.process_occupied.any())
    assert not bool(harq.allocation_mask.any())


@pytest.mark.parametrize("ack", [True, False])
def test_retries_keep_original_parameters_until_ack_or_attempt_limit(ack: bool) -> None:
    harq = _harq()
    assert _step(harq, slot=2) == 0
    identity = transmission_identity(harq, 0, 0)
    assert _step(harq, process=0, slot=6, attempts=1) == 0
    assert transmission_identity(harq, 0, 0) == identity
    assert identity.initial_slot == 2
    assert int(harq.num_attempts[0, 0]) == 2
    assert int(harq.rank[0, 0]) == 1
    assert int(harq.mcs[0, 0]) == 8
    assert float(harq.coded_tbs[0, 0]) == 1000
    assert float(harq.payload_bits[0, 0]) == 900
    assert torch.equal(harq.sinr_buffer[0, 0, :12, :1], torch.ones(12, 1))

    delivered = _step(harq, process=0, slot=10, attempts=2 if ack else 4, nack=not ack)
    assert delivered == (900 if ack else 0)
    assert not bool(harq.process_occupied[0, 0])
    assert harq.process_for_allocation(0, 0) is None
    assert int(harq.initial_slot[0, 0]) == -1
    assert float(harq.coded_tbs[0, 0]) == 0
    assert float(harq.payload_bits[0, 0]) == 0


def test_relocated_retry_replaces_only_its_process_allocation() -> None:
    harq = _harq()
    _step(harq, allocation=0, slot=2)
    _step(harq, allocation=1, slot=2)
    identity = transmission_identity(harq, 0, 0)
    other_allocations = harq.allocation_mask[0, 1].clone()

    assert _step(harq, process=0, allocation=3, slot=6, attempts=1) == 0

    assert harq.allocation_mask[0, 0].nonzero(as_tuple=True)[0].tolist() == [3]
    assert harq.process_for_allocation(0, 0) is None
    assert harq.process_for_allocation(0, 3) == 0
    assert harq.process_for_allocation(0, 1) == 1
    assert harq.retransmission_mask[0].nonzero(as_tuple=True)[0].tolist() == [1, 3]
    assert torch.equal(harq.allocation_mask[0, 1], other_allocations)
    assert transmission_identity(harq, 0, 0) == identity
    assert int(harq.num_attempts[0, 0]) == 2
    assert int(harq.rank[0, 0]) == 1
    assert int(harq.mcs[0, 0]) == 8
    assert float(harq.coded_tbs[0, 0]) == 1000
    assert float(harq.payload_bits[0, 0]) == 900
    assert torch.equal(harq.sinr_buffer[0, 0, :12, :1], torch.ones(12, 1))


@pytest.mark.parametrize("nack", [False, True])
def test_receive_parameter_mismatch_preserves_the_uplink_process(nack: bool) -> None:
    harq = _harq()
    _step(harq)

    with pytest.raises(ValueError, match="HARQ retransmissions must preserve original"):
        step_uplink_harq(
            harq,
            ue=0,
            process=0,
            allocation=3,
            slot=4,
            rank=1,
            mcs=9,
            nack=nack,
            n_attempts=1,
            coded_tbs=1000,
            payload_bits=900,
            sinr=torch.ones(12, 1),
            max_retrans=4,
        )

    assert bool(harq.process_occupied[0, 0])
    assert int(harq.num_attempts[0, 0]) == 1
    assert int(harq.mcs[0, 0]) == 8
    assert harq.process_for_allocation(0, 0) == 0
    assert harq.process_for_allocation(0, 3) is None

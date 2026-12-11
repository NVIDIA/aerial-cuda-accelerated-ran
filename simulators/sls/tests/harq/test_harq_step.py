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

"""HARQ step lifecycle — characterization tests (lock in current behavior)."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import fields, replace
from typing import Any

import pytest
import torch

from _sim_params import sim_params
from aerial_sls.harq import harq_model_from_params
from aerial_sls.harq.chase import ChaseHarq
from aerial_sls.harq.history import (
    HarqAllocationHistory,
    HarqAllocationHistoryStore,
    OriginalHarqAllocation,
)
from aerial_sls.harq.no_harq import NoHarq
from aerial_sls.harq.protocol import HarqStepInput
from aerial_sls.harq.transmission import HarqTransmissionId
from aerial_sls.sim_params import SimParams
from aerial_sls.state import HarqState, init_link_state

REAL = torch.float32


def _p() -> SimParams:
    return sim_params(
        num_tiers=0, num_ues_cell=2, num_slots=10, build_codebook=False, build_phy=False
    )


def _sinr(n: int = 12, rank: int = 1) -> torch.Tensor:
    return torch.full((n, rank), 1e6, dtype=REAL)


def _step_input(**kw: Any) -> HarqStepInput:
    base: dict[str, Any] = dict(
        uu=0,
        cp=0,
        is_harq=1,
        n_attempts=0,
        sinr_f=_sinr(),
        slot=10,
        payload_bits=500.0,
        coded_tbs=500.0,
        prb_inds=[0],
        ri_harq=1,
        mcs_ue=10,
    )
    base.update(kw)
    return HarqStepInput(**base)


def test_first_nack_schedules_all_retx_slots() -> None:
    p = _p()
    state = init_link_state(p, "dl").harq
    state.process_occupied[0, 0] = True
    retx_delay = p.harq.retransmission_delay_slots
    max_retrans = p.harq.max_harq_retransmission
    ChaseHarq(p.harq).step(
        state, [_step_input(slot=10)], retx_delay=retx_delay, max_retrans=max_retrans
    )
    for i in range(max_retrans):
        assert float(state.retransmission_slots[0, 0, i]) == pytest.approx(
            10 + retx_delay * (i + 1)
        )


def test_retx_nack_does_not_overwrite_slots() -> None:
    p = _p()
    state = init_link_state(p, "dl").harq
    state.process_occupied[0, 0] = True
    state.num_attempts[0, 0] = 1
    original = torch.tensor([14, 18, 22, 26], dtype=torch.long)
    state.retransmission_slots[0, 0, :] = original
    state.payload_bits[0, 0] = 500.0
    ChaseHarq(p.harq).step(
        state,
        [_step_input(n_attempts=1, slot=14)],
        retx_delay=p.harq.retransmission_delay_slots,
        max_retrans=p.harq.max_harq_retransmission,
    )
    assert torch.allclose(state.retransmission_slots[0, 0, :], original)


def test_nack_sets_prb_inds_in_harq_pos() -> None:
    p = _p()
    state = init_link_state(p, "dl").harq
    state.process_occupied[0, 0] = True
    prb_inds = [0, 2]
    ChaseHarq(p.harq).step(
        state,
        [_step_input(prb_inds=prb_inds, slot=5)],
        retx_delay=p.harq.retransmission_delay_slots,
        max_retrans=p.harq.max_harq_retransmission,
    )
    pos = state.allocation_mask[0, 0, :]
    for ia in range(p.num_prbgs):
        assert (float(pos[ia]) > 0.0) == (ia in prb_inds)


def test_release_clears_all_process_state() -> None:
    p = _p()
    state = init_link_state(p, "dl").harq
    state.process_occupied[0, 0] = True
    state.allocation_mask[0, 0, :] = True
    state.num_attempts[0, 0] = 3
    state.initial_slot[0, 0] = 5
    state.rank[0, 0] = 2
    state.mcs[0, 0] = 15
    state.payload_bits[0, 0] = 2000.0
    state.coded_tbs[0, 0] = 2200.0
    state.retransmission_slots[0, 0, :] = torch.tensor([10, 14, 18, 22])
    state.release_process(0, 0)
    assert not bool(state.process_occupied[0, 0])
    assert not bool(state.allocation_mask[0, 0, :].any())
    assert int(state.num_attempts[0, 0]) == 0
    assert int(state.initial_slot[0, 0]) == -1
    assert float(state.payload_bits[0, 0]) == 0.0
    assert float(state.coded_tbs[0, 0]) == 0.0
    assert bool((state.retransmission_slots[0, 0] == -1).all())


@pytest.mark.parametrize("mode", ["chase", "ir"])
def test_padded_tb_retains_both_sizes_and_delivers_only_payload_after_retries(mode: str) -> None:
    p = _p()
    state = init_link_state(p, "dl").harq
    state.process_occupied[0, 0] = True
    model = harq_model_from_params(replace(p.harq, mode=mode))
    for attempt in range(2):
        delivered = model.step(
            state,
            [_step_input(n_attempts=attempt, coded_tbs=100, payload_bits=90, slot=1 + 4 * attempt)],
            retx_delay=4,
            max_retrans=4,
        )
        assert delivered == [0]
        assert float(state.coded_tbs[0, 0]) == 100
        assert float(state.payload_bits[0, 0]) == 90

    delivered = model.step(
        state,
        [_step_input(is_harq=0, n_attempts=2, coded_tbs=100, payload_bits=90, slot=9)],
        retx_delay=4,
        max_retrans=4,
    )
    assert delivered == [90]
    assert not bool(state.process_occupied[0, 0])
    assert float(state.coded_tbs[0, 0]) == 0
    assert float(state.payload_bits[0, 0]) == 0


def test_noharq_step_ack_delivers_nack_drops() -> None:
    p = _p()
    harq = NoHarq(p.harq)
    state = init_link_state(p, "dl").harq
    state.process_occupied[0, 0] = True
    ack_tbs = harq.step(
        state,
        [_step_input(is_harq=0, payload_bits=800.0)],
        retx_delay=p.harq.retransmission_delay_slots,
        max_retrans=p.harq.max_harq_retransmission,
    )
    assert float(ack_tbs[0]) == pytest.approx(800.0)
    assert not bool(state.process_occupied[0, 0])
    state.process_occupied[0, 0] = True
    nack_tbs = harq.step(
        state,
        [_step_input(is_harq=1, payload_bits=800.0)],
        retx_delay=p.harq.retransmission_delay_slots,
        max_retrans=p.harq.max_harq_retransmission,
    )
    assert float(nack_tbs[0]) == 0.0
    assert not bool(state.process_occupied[0, 0])


def _dirty_harq_state(p: SimParams) -> HarqState:
    state = init_link_state(p, "dl").harq
    state.sinr_buffer = torch.empty(*state.process_occupied.shape, 3, 2, dtype=REAL)
    for index, field in enumerate(fields(state)):
        tensor = getattr(state, field.name)
        if isinstance(tensor, torch.Tensor):
            values = torch.arange(tensor.numel()).reshape(tensor.shape) + index + 1
            tensor.copy_(values % 2 if tensor.dtype == torch.bool else values)
    state.scheduling_prepared = True
    return state


def _assert_harq_state_equal(actual: HarqState, expected: HarqState) -> None:
    for field in fields(actual):
        observed = getattr(actual, field.name)
        reference = getattr(expected, field.name)
        if isinstance(observed, torch.Tensor):
            assert observed.dtype == reference.dtype
            assert observed.device == reference.device
            assert torch.equal(observed, reference), field.name
        elif field.name != "allocation_history":
            assert observed == reference


@pytest.mark.parametrize("processes", [[], [(2, 3), (0, 1), (2, 3), (2, 4)]])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required"),
        ),
    ],
)
def test_state_batch_release_clears_owned_fields_and_preserves_other_state(
    processes: list[tuple[int, int]], device: str
) -> None:
    state = _dirty_harq_state(_p())
    for field in fields(state):
        tensor = getattr(state, field.name)
        if isinstance(tensor, torch.Tensor):
            setattr(state, field.name, tensor.to(device))
    expected = deepcopy(state)
    reset_values = {
        "process_occupied": False,
        "allocation_mask": False,
        "num_attempts": 0,
        "retransmission_slots": -1,
        "initial_slot": -1,
        "rank": 0,
        "mcs": -1,
        "coded_tbs": 0,
        "payload_bits": 0,
        "sinr_buffer": 0,
        "sinr_rows": 0,
        "sinr_cols": 0,
    }
    for ue, process in processes:
        for name, value in reset_values.items():
            getattr(expected, name)[ue, process] = value

    state.release_processes(processes)

    _assert_harq_state_equal(state, expected)


def test_noharq_batch_release_matches_scalar_reset_with_duplicate_inputs() -> None:
    p = _p()
    state = _dirty_harq_state(p)
    expected = deepcopy(state)
    inputs = [
        _step_input(uu=2, cp=3, is_harq=0, payload_bits=125),
        _step_input(uu=0, cp=1, is_harq=1, payload_bits=250),
        _step_input(uu=2, cp=3, is_harq=0, payload_bits=77),
        _step_input(uu=2, cp=4, is_harq=0, payload_bits=500),
    ]
    for entry in inputs:
        expected.release_process(entry.uu, entry.cp)

    delivered = NoHarq(p.harq).step(state, inputs, retx_delay=4, max_retrans=4)

    assert delivered == [125, 0, 77, 500]
    _assert_harq_state_equal(state, expected)


def test_noharq_empty_batch_preserves_dirty_process_state() -> None:
    p = _p()
    state = _dirty_harq_state(p)
    expected = deepcopy(state)

    delivered = NoHarq(p.harq).step(state, [], retx_delay=4, max_retrans=4)

    assert delivered == []
    _assert_harq_state_equal(state, expected)


def test_noharq_history_releases_follow_input_order_and_observe_duplicate_reset() -> None:
    class _RecordedHistory(HarqAllocationHistoryStore):
        def release(self, identity: HarqTransmissionId) -> None:
            released.append(identity)
            super().release(identity)

    released = []
    p = _p()
    state = _dirty_harq_state(p)
    state.initial_slot[2, 3] = 7
    state.initial_slot[0, 1] = 5
    state.initial_slot[2, 4] = 8
    expected = deepcopy(state)
    history = _RecordedHistory()
    records = [
        HarqAllocationHistory(HarqTransmissionId(2, 3, 7), (OriginalHarqAllocation(16, ()),)),
        HarqAllocationHistory(HarqTransmissionId(0, 1, 5), (OriginalHarqAllocation(16, ()),)),
        HarqAllocationHistory(HarqTransmissionId(2, 4, 8), (OriginalHarqAllocation(16, ()),)),
    ]
    history.record(*records)
    state.allocation_history = history
    inputs = [
        _step_input(uu=2, cp=3, is_harq=0, payload_bits=125),
        _step_input(uu=0, cp=1, is_harq=1, payload_bits=250),
        _step_input(uu=2, cp=3, is_harq=0, payload_bits=77),
    ]
    for entry in inputs:
        expected.release_process(entry.uu, entry.cp)

    delivered = NoHarq(p.harq).step(state, inputs, retx_delay=4, max_retrans=4)

    assert delivered == [125, 0, 77]
    assert released == [
        HarqTransmissionId(2, 3, 7),
        HarqTransmissionId(0, 1, 5),
        HarqTransmissionId(2, 3, -1),
    ]
    assert history.get(records[0].identity) is None
    assert history.get(records[1].identity) is None
    assert history.get(records[2].identity) is records[2]
    _assert_harq_state_equal(state, expected)

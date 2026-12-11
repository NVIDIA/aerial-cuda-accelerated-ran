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

# tests/test_harq.py
"""Unit tests for the harq/ package (protocol, ChaseHarq, NoHarq)."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import pytest
import torch

from _sim_params import sim_params
from aerial_sls.harq.chase import ChaseHarq
from aerial_sls.harq.factory import harq_model_from_params
from aerial_sls.harq.ir import HarqIr
from aerial_sls.harq.mac import commit_harq_schedule, prepare_harq_for_scheduling
from aerial_sls.harq.no_harq import NoHarq
from aerial_sls.harq.params import HarqParams
from aerial_sls.harq.protocol import HarqStepInput
from aerial_sls.sim_params import SimParams
from aerial_sls.state import EMPTY_SLOT, HarqState, init_link_state

REAL = torch.float32


def test_default_harq_drops_nacks_delivers_acks_and_reuses_processes() -> None:
    p = _tiny_p()
    p.harq = HarqParams()
    state = _dl(p)
    model = harq_model_from_params(p.harq)
    assert state.process_occupied.shape == (p.num_ues, 16)
    assert state.due_processes.shape == (p.num_ues, 2)
    assert state.retransmission_slots.shape == (p.num_ues, 16, 4)
    assert p.harq.retransmission_delay_slots == 4
    for nack, delivered in [(True, 0.0), (False, 375.0)]:
        classification = model.classify(0, state, slot=3, n_alloc=p.num_prbgs)
        assert classification.active_processes == [0]
        outcome = HarqStepInput(
            uu=0,
            cp=0,
            is_harq=nack,
            n_attempts=0,
            sinr_f=torch.full((12, 1), 2.0, dtype=REAL),
            slot=3,
            payload_bits=375.0,
            coded_tbs=400.0,
            prb_inds=[0],
            ri_harq=1,
            mcs_ue=8,
        )
        assert model.step(
            state,
            [outcome],
            retx_delay=p.harq.retransmission_delay_slots,
            max_retrans=p.harq.max_harq_retransmission,
        ) == [delivered]
        assert not bool(state.process_occupied.any())
        assert bool((state.retransmission_slots == EMPTY_SLOT).all())
        assert torch.count_nonzero(state.num_attempts) == 0


def test_harq_sinr_buf_shape() -> None:
    """Link initialization allocates the dense SINR buffer with the expected shape."""
    p = _tiny_p()
    dl = _dl(p)
    h = dl
    n_alloc = p.num_prbgs
    nsub = p.scheduler_allocation_size_rbs * 12
    max_sinr_rows = n_alloc * nsub
    max_sinr_cols = p.max_ue_rank * (p.harq.max_harq_retransmission + 1)
    u, n_proc = p.num_ues, p.harq.max_harq_processes
    assert h.sinr_buffer.shape == (u, n_proc, max_sinr_rows, max_sinr_cols)
    assert h.sinr_cols.shape == (u, n_proc)
    assert h.sinr_cols.dtype == torch.long
    assert (h.sinr_cols == 0).all()


def _tiny_p() -> SimParams:
    return sim_params(
        num_tiers=0, num_ues_cell=2, num_slots=10, build_codebook=False, build_phy=False
    )


def _dl(p: SimParams) -> HarqState:
    return init_link_state(p, "dl").harq


@pytest.mark.parametrize("direction", ["dl", "ul"])
@pytest.mark.parametrize("retry_slot", [EMPTY_SLOT, 0, 4])
def test_slot_zero_distinguishes_assigned_retries_from_unassigned_dates(
    direction: Literal["dl", "ul"], retry_slot: int
) -> None:
    p = _tiny_p()
    state = init_link_state(p, direction).harq
    assert bool((state.retransmission_slots == EMPTY_SLOT).all())
    state.process_occupied[0, 0] = True
    state.num_attempts[0, 0] = 1
    state.retransmission_slots[0, 0, 0] = retry_slot

    prepare_harq_for_scheduling(state, range(p.num_ues), 0, enabled=True)
    assert state.due_processes[0].tolist() == ([0, -1] if retry_slot == 0 else [-1, -1])
    classified = ChaseHarq(p.harq).classify(ue_id=0, harq=state, slot=0, n_alloc=p.num_prbgs)
    assert classified.status == (2 if retry_slot == 0 else 1)

    state.release_process(0, 0)
    assert bool((state.retransmission_slots[0, 0] == EMPTY_SLOT).all())
    state.process_occupied[0, 0] = True
    prepare_harq_for_scheduling(state, range(p.num_ues), 0, enabled=True)
    assert state.due_processes[0].tolist() == [-1, -1]


def test_prepare_and_commit_harq_schedule() -> None:
    p = _tiny_p()
    dl = _dl(p)
    dl.process_occupied[0, 0] = True
    dl.num_attempts[0, 0] = 1
    dl.retransmission_slots[0, 0, 0] = 5
    dl.allocation_mask[0, 0, 0] = True

    prepare_harq_for_scheduling(dl, range(p.num_ues), 5, enabled=True)

    assert dl.due_processes[0].tolist() == [0, -1]
    assert int(dl.new_process[0]) == 1
    assert not bool(dl.process_occupied[0, 1])

    schedule = init_link_state(p, "dl").schedule
    schedule.served_ues[0, 0, 0] = 0
    schedule.served_processes[0, 0, 0] = 1
    schedule.rank[0, 0, 0, 0] = 1
    schedule.mcs[0, 0, 0, 0] = 8
    schedule.tbs[0, 0, 0, 0] = 100
    commit_harq_schedule(dl, schedule, slot=4)

    assert bool(dl.process_occupied[0, 1])
    assert not dl.scheduling_prepared


def test_classify_status1_no_retx() -> None:
    """UE with no occupied processes → status=1, one new process allocated."""
    p = _tiny_p()
    dl = _dl(p)
    harq = ChaseHarq(p.harq)
    cls = harq.classify(ue_id=0, harq=dl, slot=1, n_alloc=p.num_prbgs)
    assert cls.status == 1
    assert len(cls.active_processes) == 1
    proc = cls.active_processes[0]
    assert proc >= 0  # 0-based
    # Process was marked occupied
    assert bool(dl.process_occupied[0, proc])


def test_classify_status1_no_free_process() -> None:
    """All processes occupied → status=1 but active_processes is empty (UE unschedulable)."""
    p = _tiny_p()
    dl = _dl(p)
    harq = ChaseHarq(p.harq)
    dl.process_occupied[0, :] = True
    cls = harq.classify(ue_id=0, harq=dl, slot=1, n_alloc=p.num_prbgs)
    assert cls.status == 1
    assert cls.active_processes == []


def test_classify_status2_one_pending_retx() -> None:
    """One process due for retransmission this slot → status=2."""
    p = _tiny_p()
    dl = _dl(p)
    harq = ChaseHarq(p.harq)
    # Occupy process 0, schedule it for slot=5
    dl.process_occupied[0, 0] = True
    dl.retransmission_slots[0, 0, 0] = 5
    cls = harq.classify(ue_id=0, harq=dl, slot=5, n_alloc=p.num_prbgs)
    assert cls.status == 2
    assert 0 in cls.active_processes  # process 0 (0-based) is the retx


def test_classify_status3_two_pending_retxs() -> None:
    """Two processes due for retx this slot → status=3, no new process allocated."""
    p = _tiny_p()
    dl = _dl(p)
    harq = ChaseHarq(p.harq)
    n_alloc = p.num_prbgs
    # Occupy processes 0 and 1, both scheduled for slot=3
    for proc in [0, 1]:
        dl.process_occupied[0, proc] = True
        dl.retransmission_slots[0, proc, 0] = 3
        dl.allocation_mask[0, proc, 0] = True
    cls = harq.classify(ue_id=0, harq=dl, slot=3, n_alloc=n_alloc)
    assert cls.status == 3
    assert len(cls.active_processes) == 2
    # retx_alloc[0] should be 1 or 2 (one of the two processes retransmits on alloc 0)
    assert cls.retx_alloc[0] in (1, 2)


def _make_sinr(n: int = 12, rank: int = 1) -> torch.Tensor:
    """Fake SINR tensor (n subcarriers, rank streams)."""
    return torch.full((n, rank), 1e6, dtype=REAL)


def test_step_ack_first_tx_delivers_tbs() -> None:
    """ACK on first transmission releases process and returns payload_bits."""
    p = _tiny_p()
    dl = _dl(p)
    harq = ChaseHarq(p.harq)
    dl.process_occupied[0, 0] = True

    inp = HarqStepInput(
        uu=0,
        cp=0,
        is_harq=0,  # ACK
        n_attempts=0,
        sinr_f=_make_sinr(),
        slot=1,
        payload_bits=500.0,
        coded_tbs=500.0,
        prb_inds=[0],
        ri_harq=1,
        mcs_ue=10,
    )
    delivered = harq.step(
        dl,
        [inp],
        retx_delay=p.harq.retransmission_delay_slots,
        max_retrans=p.harq.max_harq_retransmission,
    )[0]
    assert delivered == pytest.approx(500.0)
    assert not bool(dl.process_occupied[0, 0])
    assert int(dl.num_attempts[0, 0]) == 0


def test_step_nack_first_tx_schedules_retx() -> None:
    """NACK on first tx: increments attempts, stores state, schedules retx slots."""
    p = _tiny_p()
    dl = _dl(p)
    harq = ChaseHarq(p.harq)
    dl.process_occupied[0, 0] = True

    inp = HarqStepInput(
        uu=0,
        cp=0,
        is_harq=1,  # NACK
        n_attempts=0,
        sinr_f=_make_sinr(),
        slot=3,
        payload_bits=500.0,
        coded_tbs=500.0,
        prb_inds=[0],
        ri_harq=1,
        mcs_ue=10,
    )
    delivered = harq.step(
        dl,
        [inp],
        retx_delay=p.harq.retransmission_delay_slots,
        max_retrans=p.harq.max_harq_retransmission,
    )[0]
    assert delivered == pytest.approx(0.0)
    assert int(dl.num_attempts[0, 0]) == 1
    assert bool(dl.allocation_mask[0, 0, 0])
    assert float(dl.payload_bits[0, 0]) == pytest.approx(500.0)
    assert int(dl.rank[0, 0]) == 1
    assert int(dl.mcs[0, 0]) == 10
    # retx slots: slot + retx_delay * [1, 2, 3, 4]
    expected_slot = 3 + p.harq.retransmission_delay_slots
    assert int(dl.retransmission_slots[0, 0, 0]) == expected_slot
    assert int(dl.sinr_cols[0, 0]) > 0


def test_step_ack_retx_delivers_payload_bits() -> None:
    """ACK on a retransmission delivers the STORED (first-tx) TBS, not current."""
    p = _tiny_p()
    dl = _dl(p)
    harq = ChaseHarq(p.harq)
    dl.process_occupied[0, 0] = True
    dl.num_attempts[0, 0] = 1
    dl.payload_bits[0, 0] = 800.0

    inp = HarqStepInput(
        uu=0,
        cp=0,
        is_harq=0,
        n_attempts=1,
        sinr_f=_make_sinr(),
        slot=7,
        payload_bits=800.0,
        coded_tbs=800.0,
        prb_inds=[0],
        ri_harq=1,
        mcs_ue=10,
    )
    delivered = harq.step(
        dl,
        [inp],
        retx_delay=p.harq.retransmission_delay_slots,
        max_retrans=p.harq.max_harq_retransmission,
    )[0]
    assert delivered == pytest.approx(800.0)
    assert not bool(dl.process_occupied[0, 0])


def test_step_max_retx_nack_releases_no_delivery() -> None:
    """NACK at max retransmissions releases process without delivering TBS."""
    p = _tiny_p()
    dl = _dl(p)
    harq = ChaseHarq(p.harq)
    dl.process_occupied[0, 0] = True
    max_r = p.harq.max_harq_retransmission

    inp = HarqStepInput(
        uu=0,
        cp=0,
        is_harq=1,  # still NACK
        n_attempts=max_r,  # already at maximum
        sinr_f=_make_sinr(),
        slot=20,
        payload_bits=300.0,
        coded_tbs=300.0,
        prb_inds=[0],
        ri_harq=1,
        mcs_ue=8,
    )
    delivered = harq.step(
        dl,
        [inp],
        retx_delay=p.harq.retransmission_delay_slots,
        max_retrans=max_r,
    )[0]
    assert delivered == pytest.approx(0.0)
    assert not bool(dl.process_occupied[0, 0])


def test_no_harq_classify_always_status1() -> None:
    """NoHarq.classify() always returns status=1 regardless of slot."""
    p = _tiny_p()
    dl = _dl(p)
    harq = NoHarq(p.harq)
    # Even if another process is occupied (but not a retx), status is 1
    cls = harq.classify(ue_id=0, harq=dl, slot=99, n_alloc=p.num_prbgs)
    assert cls.status == 1
    assert cls.retx_alloc == [0] * p.num_prbgs


def test_step_nack_stores_sinr_in_dense_buf() -> None:
    """NACK: sinr_f is written into harq_sinr_buf and cols counter is updated."""
    p = _tiny_p()
    dl = _dl(p)
    harq = ChaseHarq(p.harq)
    dl.process_occupied[0, 0] = True
    sinr = _make_sinr(12, 2)  # (12, 2) — rank-2

    inp = HarqStepInput(
        uu=0,
        cp=0,
        is_harq=1,
        n_attempts=0,
        sinr_f=sinr,
        slot=3,
        payload_bits=500.0,
        coded_tbs=500.0,
        prb_inds=[0],
        ri_harq=2,
        mcs_ue=10,
    )
    harq.step(
        dl,
        [inp],
        retx_delay=p.harq.retransmission_delay_slots,
        max_retrans=p.harq.max_harq_retransmission,
    )

    assert int(dl.sinr_cols[0, 0]) == 2
    assert int(dl.sinr_rows[0, 0]) == 12
    assert torch.allclose(dl.sinr_buffer[0, 0, :12, :2], sinr)


def test_step_nack_stores_sinr_rows_in_dense_buf() -> None:
    """NACK: harq_sinr_rows records the correct row count alongside cols."""
    p = _tiny_p()
    dl = _dl(p)
    harq = ChaseHarq(p.harq)
    dl.process_occupied[0, 0] = True
    uu, cp = 0, 0

    # Use a non-trivial shape: 24 rows (2 allocs × 12 subcarriers), rank-2 → 2 cols
    sinr = torch.rand(24, 2, dtype=REAL)

    inp = HarqStepInput(
        uu=uu,
        cp=cp,
        is_harq=1,
        n_attempts=0,
        sinr_f=sinr,
        slot=5,
        payload_bits=300.0,
        coded_tbs=300.0,
        prb_inds=[0],
        ri_harq=2,
        mcs_ue=10,
    )
    harq.step(
        dl,
        [inp],
        retx_delay=p.harq.retransmission_delay_slots,
        max_retrans=p.harq.max_harq_retransmission,
    )

    assert int(dl.sinr_rows[uu, cp]) == 24
    assert int(dl.sinr_cols[uu, cp]) == 2
    assert torch.allclose(dl.sinr_buffer[uu, cp, :24, :2], sinr)


def test_step_nack_and_ack() -> None:
    """step: NACK entry stores state; ACK entry delivers TBS."""
    p = _tiny_p()
    dl = _dl(p)
    harq_model = ChaseHarq(p.harq)
    dl.process_occupied[0, 0] = True
    dl.process_occupied[1, 0] = True
    sinr0 = _make_sinr(12, 1)
    sinr1 = _make_sinr(12, 1)

    delivered = harq_model.step(
        dl,
        [
            HarqStepInput(
                uu=0,
                cp=0,
                is_harq=1,
                n_attempts=0,
                sinr_f=sinr0,
                slot=3,
                payload_bits=500.0,
                coded_tbs=500.0,
                prb_inds=[0],
                ri_harq=1,
                mcs_ue=10,
            ),
            HarqStepInput(
                uu=1,
                cp=0,
                is_harq=0,
                n_attempts=0,
                sinr_f=sinr1,
                slot=3,
                payload_bits=700.0,
                coded_tbs=700.0,
                prb_inds=[0],
                ri_harq=1,
                mcs_ue=10,
            ),
        ],
        retx_delay=p.harq.retransmission_delay_slots,
        max_retrans=p.harq.max_harq_retransmission,
    )

    assert delivered[0] == pytest.approx(0.0)
    assert int(dl.num_attempts[0, 0]) == 1
    assert int(dl.sinr_cols[0, 0]) == 1
    assert torch.allclose(dl.sinr_buffer[0, 0, :12, :1], sinr0)
    assert delivered[1] == pytest.approx(700.0)
    assert not bool(dl.process_occupied[1, 0])


def test_ir_nack_combines_stored_samples_before_ack_releases_the_process() -> None:
    p = _tiny_p()
    state = _dl(p)
    model = HarqIr(p.harq)
    classification = model.classify(0, state, slot=1, n_alloc=p.num_prbgs)
    assert classification.status == 1
    assert classification.active_processes == [0]
    samples = torch.arange(1, 13, dtype=REAL).reshape(12, 1)
    nack = HarqStepInput(
        uu=0,
        cp=0,
        is_harq=True,
        n_attempts=0,
        sinr_f=samples,
        slot=1,
        payload_bits=375.0,
        coded_tbs=400.0,
        prb_inds=[0],
        ri_harq=1,
        mcs_ue=1,
    )
    assert model.step(
        state,
        [nack],
        retx_delay=p.harq.retransmission_delay_slots,
        max_retrans=p.harq.max_harq_retransmission,
    ) == [0.0]
    assert int(state.num_attempts[0, 0]) == 1
    assert state.retransmission_slots[0, 0].tolist() == [5, 9, 13, 17]
    torch.testing.assert_close(state.sinr_buffer[0, 0, :12, :1], samples)
    retry = model.classify(0, state, slot=5, n_alloc=p.num_prbgs)
    assert retry.status == 2
    assert retry.active_processes == [0, 1]
    current = torch.full_like(samples, 20.0)
    table = torch.tensor([[0, 2, 128, 0.25], [1, 2, 256, 0.5]], dtype=REAL)
    combined, mcs, rounds = model.combine(
        current,
        state.sinr_buffer[0, 0, :12, :1],
        mcs_ue=1,
        n_attempts=int(state.num_attempts[0, 0]),
        mcs_table=table,
        harq_retr=True,
    )
    torch.testing.assert_close(combined, torch.cat((current, samples), dim=1))
    assert (mcs, rounds) == (0, 2)
    assert model.step(
        state,
        [replace(nack, is_harq=False, n_attempts=1, sinr_f=combined, slot=5)],
        retx_delay=p.harq.retransmission_delay_slots,
        max_retrans=p.harq.max_harq_retransmission,
    ) == [375.0]
    assert not bool(state.process_occupied[0, 0])
    assert int(state.num_attempts[0, 0]) == 0
    assert int(state.sinr_rows[0, 0]) == int(state.sinr_cols[0, 0]) == 0
    assert bool((state.retransmission_slots[0, 0] == EMPTY_SLOT).all())
    assert not bool(state.allocation_mask[0, 0].any())

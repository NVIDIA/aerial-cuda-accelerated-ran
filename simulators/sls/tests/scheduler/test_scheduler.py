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

"""Offline tests for the greedy MU-MIMO PF scheduler.

Deterministic behaviour pinned with constructed inputs: the HARQ
picker, greedy single-UE selection + PF-weight advance, MU-MIMO pairing vs the
`rcond`-gated reject-and-release path, HARQ-retransmission pairing + new-process
reservation/release, NFB payload preservation, and the scope guards.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest
import torch

from aerial_sls.feedback.process import CsiSource, SchedulerFeedback, SchedulerReport
from aerial_sls.harq import commit_harq_schedule, prepare_harq_for_scheduling
from aerial_sls.harq.transmission import HarqTransmissionId, record_transmission
from aerial_sls.link_adaptation import ILLA, link_adaptation_model_from_params
from aerial_sls.phy import default_phy_params
from aerial_sls.runtime import RuntimeContext
from aerial_sls.scheduler import GreedyPfScheduler, Scheduler, find_next_avail_harq_process
from aerial_sls.scheduler.factory import scheduler_model_from_params
from aerial_sls.scheduler.greedy import algorithm as greedy_algorithm
from aerial_sls.scheduler.greedy.algorithm import _Cell
from aerial_sls.scheduler.model import CellScheduleContext, PriorityResult
from aerial_sls.scheduler.precoding import post_rzf_sinr, rzf_precoder
from aerial_sls.sim_params import SimParams
from aerial_sls.state import (
    HarqState,
    LinkState,
    ScheduleState,
    TrafficState,
)
from aerial_sls.traffic import ArrivalSchedule, FileArrival
from aerial_sls.traffic.payload import FilePayloadState

COMPLEX = torch.complex64
REAL = torch.float32

N_PORTS = 4
N_ALLOC = 1
MAX_UE_RANK = 2
N_PROC = 4
N_RETX = 4
MU = 8
TB_RANK = 2
BS_RANK = 8
NUM_RX = 2


class _TestParams(SimParams):
    inp: SimpleNamespace


class _TestLinkState(LinkState):
    _test_report: SchedulerReport


def _schedule_cell(
    p: _TestParams,
    dl: _TestLinkState,
    serving: torch.Tensor,
    cell: int,
    num_valid_slots: int,
    *,
    csi_report: SchedulerReport,
) -> PriorityResult[_Cell] | None:
    return GreedyPfScheduler().schedule_cell(
        CellScheduleContext(
            params=p,
            link=dl,
            serving_cell_ues=serving,
            cell=cell,
            num_valid_slots=num_valid_slots,
            feedback=SchedulerFeedback({cast(CsiSource, p.dl_report_source): csi_report}),
            illa=ILLA(),
        )
    )


def _schedule(
    p: _TestParams,
    dl: _TestLinkState,
    serving: torch.Tensor,
    cell: int,
    pf_average_tbs: torch.Tensor,
    num_valid_slots: int,
    slot: int,
    *,
    csi_report: SchedulerReport | None = None,
) -> tuple[_TestParams, _TestLinkState, torch.Tensor]:
    dl.pf_average_tbs.copy_(pf_average_tbs)
    prepare_harq_for_scheduling(
        dl.harq,
        range(p.num_ues),
        slot,
        enabled=getattr(p.harq, "mode", "chase") != "off",
    )
    _schedule_cell(
        p,
        dl,
        serving,
        cell,
        num_valid_slots,
        csi_report=dl._test_report if csi_report is None else csi_report,
    )
    commit_harq_schedule(dl.harq, dl.schedule, slot=slot)
    return p, dl, dl.pf_average_tbs


def _params(
    num_cells: int = 1, num_ues: int = 2, n_alloc: int = N_ALLOC, traffic_model: int = 0
) -> _TestParams:
    inp = SimpleNamespace(
        srs_or_csirs_based_dl_bf=2,
        phy_abs_method=2,
        max_ue_rank=MAX_UE_RANK,
        traffic_model=traffic_model,
    )
    return cast(
        _TestParams,
        SimpleNamespace(
            runtime=RuntimeContext(device="cpu"),
            inp=inp,
            # flat user-input fields (mirror of SimParams flattening).
            **vars(inp),
            num_cells=num_cells,
            num_ues=num_ues,
            dl_report_source="csirs",
            scheduler=Scheduler(),
            num_prbgs=n_alloc,
            num_antenna_ports_report=N_PORTS,
            target_bler_pdsch=0.1,
            alpha_sched=1.0,
            harq=SimpleNamespace(
                max_harq_proc_per_slot=2, max_harq_processes=N_PROC, max_harq_retransmission=N_RETX
            ),
            phy=default_phy_params(),
            traffic_size_file=0.5 * 2**20 * 8,
            traffic_size_file_counter=torch.zeros(num_ues, dtype=REAL),
        ),
    )


def _state(num_cells: int = 1, num_ues: int = 2, n_alloc: int = N_ALLOC) -> _TestLinkState:
    u, c = num_ues, num_cells
    harq = HarqState(
        process_occupied=torch.zeros(u, N_PROC, dtype=torch.bool),
        allocation_mask=torch.zeros(u, N_PROC, n_alloc, dtype=torch.bool),
        num_attempts=torch.zeros(u, N_PROC, dtype=torch.long),
        retransmission_slots=torch.full((u, N_PROC, N_RETX), -1, dtype=torch.long),
        initial_slot=torch.full((u, N_PROC), -1, dtype=torch.long),
        rank=torch.zeros(u, N_PROC, dtype=torch.long),
        mcs=torch.full((u, N_PROC), -1, dtype=torch.long),
        coded_tbs=torch.zeros(u, N_PROC, dtype=REAL),
        payload_bits=torch.zeros(u, N_PROC, dtype=REAL),
        sinr_buffer=torch.zeros(u, N_PROC, n_alloc * 12, MAX_UE_RANK * (N_RETX + 1), dtype=REAL),
        sinr_cols=torch.zeros(u, N_PROC, dtype=torch.long),
        sinr_rows=torch.zeros(u, N_PROC, dtype=torch.long),
        ack_nack=torch.zeros(u, TB_RANK, n_alloc, dtype=torch.bool),
        due_processes=torch.full((u, 2), -1, dtype=torch.long),
        new_process=torch.full((u,), -1, dtype=torch.long),
    )
    link = _TestLinkState(
        direction="dl",
        traffic=TrafficState(
            active_mask=torch.ones(u, dtype=torch.bool),
            file_size_remaining=torch.zeros(u, dtype=REAL),
            arrival_slot=torch.full((u,), -1, dtype=torch.long),
        ),
        harq=harq,
        olla_offsets=torch.ones(u, BS_RANK, dtype=REAL),
        schedule=ScheduleState(
            served_ues=torch.full((c, MU, n_alloc), -1, dtype=torch.long),
            served_processes=torch.full((c, MU, n_alloc), -1, dtype=torch.long),
            rank=torch.zeros(c, TB_RANK, MU, n_alloc, dtype=torch.long),
            mcs=torch.full((c, TB_RANK, MU, n_alloc), -1, dtype=torch.long),
            tbs=torch.zeros(c, TB_RANK, MU, n_alloc, dtype=REAL),
        ),
        tx_precoder=torch.zeros(c, N_PORTS, BS_RANK, n_alloc, dtype=COMPLEX),
        pf_average_tbs=torch.full((u,), 1e-3, dtype=REAL),
    )
    link._test_report = SchedulerReport(
        direction="dl",
        reported_precoder=torch.zeros(u, N_PORTS, MAX_UE_RANK, n_alloc, MAX_UE_RANK, dtype=COMPLEX),
        reported_rank=torch.ones(u, dtype=torch.long),
        reported_sinr=torch.zeros(u, MAX_UE_RANK, n_alloc, MAX_UE_RANK, dtype=REAL),
    )
    return link


def _orthogonal_report(
    dl: _TestLinkState, uu: int, *, rank: int = 1, sinr: float = 30.0, basis: int = 0
) -> None:
    """Fill UE ``uu``'s reported BF with an orthonormal beam (per port) + SINR."""
    dl._test_report.reported_rank[uu] = rank
    for layer in range(rank):
        col = (basis + layer) % N_PORTS
        v = torch.zeros(N_PORTS, dtype=COMPLEX)
        v[col] = 1.0
        dl._test_report.reported_precoder[uu, :, layer, 0, rank - 1] = v
        assert dl._test_report.reported_sinr is not None
        dl._test_report.reported_sinr[uu, layer, 0, rank - 1] = sinr


def _rank1_all_allocations(
    link: _TestLinkState,
    ue: int,
    *,
    sinr: float,
    basis: int,
) -> None:
    link._test_report.reported_rank[ue] = 1
    for allocation in range(link._test_report.reported_precoder.shape[3]):
        vector = torch.zeros(N_PORTS, dtype=COMPLEX)
        vector[basis] = 1.0
        link._test_report.reported_precoder[ue, :, 0, allocation, 0] = vector
        assert link._test_report.reported_sinr is not None
        link._test_report.reported_sinr[ue, 0, allocation, 0] = sinr


# --------------------------------------------------------------------------- #
# 1. HARQ picker
# --------------------------------------------------------------------------- #
def test_find_next_avail_harq_process() -> None:
    assert find_next_avail_harq_process(torch.tensor([0.0, 0.0, 0.0])) == 0
    assert find_next_avail_harq_process(torch.tensor([1.0, 0.0, 0.0])) == 1
    assert find_next_avail_harq_process(torch.tensor([1.0, 1.0, 0.0, 1.0])) == 2
    assert find_next_avail_harq_process(torch.tensor([1.0, 1.0, 1.0])) is None
    assert find_next_avail_harq_process(torch.zeros(0)) is None


# --------------------------------------------------------------------------- #
# 2. scope guards
# --------------------------------------------------------------------------- #
def test_scope_guard_phy_abs_method() -> None:
    dl, p = _state(), _params()
    p.phy_abs_method = 1
    with pytest.raises(NotImplementedError):
        _schedule(p, dl, torch.zeros(2, dtype=REAL), 0, torch.full((2,), 1e-3), 0, 1)


def test_scope_guard_srs_based_bf() -> None:
    dl, p = _state(), _params()
    p.srs_or_csirs_based_dl_bf = 1
    with pytest.raises(NotImplementedError, match="enable use_srs_channel"):
        _schedule(p, dl, torch.zeros(2, dtype=REAL), 0, torch.full((2,), 1e-3), 0, 1)


# --------------------------------------------------------------------------- #
# 3. empty cell / inactive UEs
# --------------------------------------------------------------------------- #
def test_no_active_ues_resets_and_returns() -> None:
    dl, p = _state(), _params()
    dl.schedule.served_ues[0, 0, 0] = 99
    dl.traffic.active_mask[:] = False
    p, dl, sched = _schedule(p, dl, torch.zeros(2, dtype=REAL), 0, torch.full((2,), 1e-3), 0, 1)
    assert int(dl.schedule.served_ues[0, 0, 0]) == -1
    assert torch.allclose(sched, torch.full((2,), 1e-3))


# --------------------------------------------------------------------------- #
# 4. Single-UE scheduling of a new transport block and PF update
# --------------------------------------------------------------------------- #
def test_single_ue_scheduled_and_pf_advances() -> None:
    dl, p = _state(num_ues=1), _params(num_ues=1)
    _orthogonal_report(dl, 0, rank=1, sinr=30.0, basis=0)
    sched0 = torch.full((1,), 1e-3)
    num_valid = 4
    p, dl, sched = _schedule(p, dl, torch.zeros(1, dtype=REAL), 0, sched0.clone(), num_valid, 1)

    assert int(dl.schedule.served_ues[0, 0, 0]) == 0
    assert int(dl.schedule.served_processes[0, 0, 0]) == 0
    assert int(dl.schedule.rank[0, 0, 0, 0]) == 1
    mcs = int(dl.schedule.mcs[0, 0, 0, 0])
    assert mcs >= 0
    tbs = float(dl.schedule.tbs[0, 0, 0, 0])
    assert tbs > 0.0
    # scheduled_tbs advanced by tbs/(numValidSlots+1).
    assert float(sched[0]) == pytest.approx(1e-3 + tbs / (num_valid + 1))
    assert sched.data_ptr() == dl.pf_average_tbs.data_ptr()


# --------------------------------------------------------------------------- #
# 5. greedy ordering — higher PF metric UE is selected first
# --------------------------------------------------------------------------- #
def test_greedy_picks_higher_pf_first() -> None:
    dl, p = _state(num_ues=2), _params(num_ues=2)
    # orthogonal beams so MU-MIMO is feasible; UE1 has higher reported SINR.
    _orthogonal_report(dl, 0, rank=1, sinr=5.0, basis=0)
    _orthogonal_report(dl, 1, rank=1, sinr=30.0, basis=1)
    p, dl, sched = _schedule(p, dl, torch.zeros(2, dtype=REAL), 0, torch.full((2,), 1e-3), 0, 1)
    # UE1 (0-based id 1) is selected into the first MU-MIMO position.
    assert int(dl.schedule.served_ues[0, 0, 0]) == 1


def test_mu_mimo_pairs_orthogonal_ues(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise real MU pairing through the module names rebound by timing benchmarks.

    Args:
        monkeypatch: Fixture restoring the instrumented precoder and SINR names.
    """
    assert greedy_algorithm.rzf_precoder is rzf_precoder
    assert greedy_algorithm.post_rzf_sinr is post_rzf_sinr
    calls = {"precoder": 0, "cached_gram": 0, "sinr": 0}

    def timed_precoder(
        h_eff: torch.Tensor, regularization: float, gram: torch.Tensor | None = None
    ) -> torch.Tensor:
        calls["precoder"] += 1
        calls["cached_gram"] += gram is not None
        return rzf_precoder(h_eff, regularization, gram)

    def timed_sinr(
        h_eff: torch.Tensor, precoder: torch.Tensor, weight: torch.Tensor | None = None
    ) -> torch.Tensor:
        calls["sinr"] += 1
        return post_rzf_sinr(h_eff, precoder, weight)

    monkeypatch.setattr(greedy_algorithm, "rzf_precoder", timed_precoder)
    monkeypatch.setattr(greedy_algorithm, "post_rzf_sinr", timed_sinr)
    dl, p = _state(num_ues=2), _params(num_ues=2)
    _orthogonal_report(dl, 0, rank=1, sinr=30.0, basis=0)
    _orthogonal_report(dl, 1, rank=1, sinr=30.0, basis=1)
    p, dl, sched = _schedule(p, dl, torch.zeros(2, dtype=REAL), 0, torch.full((2,), 1e-3), 0, 1)
    served = {int(x) for x in dl.schedule.served_ues[0, :, 0].tolist() if x != -1}
    assert served == {0, 1}  # both paired
    assert all(count > 0 for count in calls.values())


def test_scheduler_uses_the_passed_csi_report() -> None:
    dl, p = _state(num_ues=1), _params(num_ues=1)
    _orthogonal_report(dl, 0, rank=1, sinr=30.0, basis=0)
    assert dl._test_report.reported_sinr is not None
    report = SchedulerReport(
        direction="dl",
        reported_precoder=dl._test_report.reported_precoder.clone(),
        reported_rank=dl._test_report.reported_rank.clone(),
        reported_sinr=dl._test_report.reported_sinr.clone(),
    )
    dl._test_report.reported_precoder.zero_()
    dl._test_report.reported_sinr.zero_()
    dl._test_report.reported_rank.zero_()
    dl.pf_average_tbs.fill_(1e-3)
    prepare_harq_for_scheduling(dl.harq, range(p.num_ues), 1, enabled=True)

    _schedule_cell(
        p,
        dl,
        torch.zeros(1, dtype=REAL),
        0,
        0,
        csi_report=report,
    )

    assert int(dl.schedule.served_ues[0, 0, 0]) == 0


def test_scheduler_reads_harq_state_without_mutating_it() -> None:
    dl, p = _state(num_ues=1), _params(num_ues=1)
    _orthogonal_report(dl, 0, rank=1, sinr=30.0, basis=0)
    dl.pf_average_tbs.fill_(1e-3)
    prepare_harq_for_scheduling(dl.harq, range(p.num_ues), 1, enabled=True)
    before = {
        "process_occupied": dl.harq.process_occupied.clone(),
        "allocation_mask": dl.harq.allocation_mask.clone(),
        "due_processes": dl.harq.due_processes.clone(),
        "new_process": dl.harq.new_process.clone(),
    }

    _schedule_cell(
        p,
        dl,
        torch.zeros(1, dtype=REAL),
        0,
        0,
        csi_report=dl._test_report,
    )

    for name, expected in before.items():
        assert torch.equal(getattr(dl.harq, name), expected)


def test_scheduler_requires_prepared_harq_state() -> None:
    dl, p = _state(num_ues=1), _params(num_ues=1)
    _orthogonal_report(dl, 0, rank=1, sinr=30.0, basis=0)
    dl.pf_average_tbs.fill_(1e-3)

    with pytest.raises(ValueError, match="prepared"):
        _schedule_cell(
            p,
            dl,
            torch.zeros(1, dtype=REAL),
            0,
            0,
            csi_report=dl._test_report,
        )


# --------------------------------------------------------------------------- #
# 6. rcond reject + new-process release for an unschedulable 2nd UE
# --------------------------------------------------------------------------- #
def test_parallel_ue_rejected_and_process_released() -> None:
    dl, p = _state(num_ues=2), _params(num_ues=2)
    # identical beams -> [hEff_sel, add] is rank-deficient -> rcond gate rejects.
    _orthogonal_report(dl, 0, rank=1, sinr=30.0, basis=0)
    _orthogonal_report(dl, 1, rank=1, sinr=30.0, basis=0)
    p, dl, sched = _schedule(p, dl, torch.zeros(2, dtype=REAL), 0, torch.full((2,), 1e-3), 0, 1)
    served = {int(x) for x in dl.schedule.served_ues[0, :, 0].tolist() if x != -1}
    assert served == {0}  # only UE0 scheduled
    # UE1 reserved process 1 at status-classification, then released (unscheduled).
    assert not bool(dl.harq.process_occupied[1, 0])


# --------------------------------------------------------------------------- #
# 7. HARQ retransmission pairing + reserved-new-process release
# --------------------------------------------------------------------------- #
def test_harq_retransmission_scheduled_and_new_process_released() -> None:
    dl, p = _state(num_ues=1), _params(num_ues=1)
    _orthogonal_report(dl, 0, rank=1, sinr=30.0, basis=0)
    slot = 5
    # process 1 occupied, scheduled to retransmit this slot, with a position.
    dl.harq.process_occupied[0, 0] = True
    dl.harq.num_attempts[0, 0] = 1
    dl.harq.retransmission_slots[0, 0, 0] = slot
    dl.harq.allocation_mask[0, 0, 0] = True
    dl.harq.rank[0, 0] = 1
    dl.harq.mcs[0, 0] = 10
    dl.harq.coded_tbs[0, 0] = 1234.0

    p, dl, sched = _schedule(p, dl, torch.zeros(1, dtype=REAL), 0, torch.full((1,), 1e-3), 0, slot)

    assert int(dl.schedule.served_ues[0, 0, 0]) == 0
    assert int(dl.schedule.served_processes[0, 0, 0]) == 0
    assert int(dl.schedule.mcs[0, 0, 0, 0]) == 10
    # The new process (2) reserved for a new transport block was released unused.
    assert not bool(dl.harq.process_occupied[0, 1])
    # Status-2 PF updates count only the new transport block, which was not scheduled.
    assert float(sched[0]) == pytest.approx(1e-3)


# --------------------------------------------------------------------------- #
# 7b. allocation / rank / layer limits are respected
# --------------------------------------------------------------------------- #
def test_scheduler_respects_layer_rank_and_uniqueness_limits() -> None:
    """Many orthogonal rank-1 UEs: served set is unique, total layers never
    exceeds the antenna-port count, and every reported rank is within bounds."""
    n_ue = 6
    dl, p = _state(num_ues=n_ue), _params(num_ues=n_ue)
    for uu in range(n_ue):
        _orthogonal_report(dl, uu, rank=1, sinr=30.0, basis=uu % N_PORTS)
    p, dl, sched = _schedule(
        p, dl, torch.zeros(n_ue, dtype=REAL), 0, torch.full((n_ue,), 1e-3), 0, 1
    )

    served = [int(x) for x in dl.schedule.served_ues[0, :, 0].tolist() if x != -1]
    assert len(served) == len(set(served))  # no UE scheduled twice
    assert 1 <= len(served) <= N_PORTS  # bounded by ports
    assert all(0 <= u < n_ue for u in served)  # valid 0-based ids
    ranks = dl.schedule.rank[0, 0, :, 0]
    assert bool((ranks <= MAX_UE_RANK).all())
    assert float(dl.schedule.rank[0, 0, :, 0].sum()) <= N_PORTS + 1e-9
    # reserved HARQ processes are valid 0-based ids within range.
    procs = [int(x) for x in dl.schedule.served_processes[0, :, 0].tolist() if x != -1]
    assert all(0 <= pr < N_PROC for pr in procs)


def test_single_rank2_ue_layers_within_bounds() -> None:
    dl, p = _state(num_ues=1), _params(num_ues=1)
    _orthogonal_report(dl, 0, rank=2, sinr=30.0, basis=0)
    p, dl, sched = _schedule(p, dl, torch.zeros(1, dtype=REAL), 0, torch.full((1,), 1e-3), 0, 1)
    assert int(dl.schedule.served_ues[0, 0, 0]) == 0
    assert int(dl.schedule.rank[0, 0, 0, 0]) == 2
    assert float(dl.schedule.rank[0, 0, :, 0].sum()) <= N_PORTS + 1e-9
    # the written BF matrix only fills the scheduled layers (<= n_ports columns).
    assert dl.tx_precoder[0, :, 0:2, 0].abs().sum() > 0.0


def test_single_rank2_ue_uses_rank2_cuphy_curve_for_seed_selection() -> None:
    dl, p = _state(num_ues=1), _params(num_ues=1)
    _orthogonal_report(dl, 0, rank=2, sinr=0.51, basis=0)
    dl._test_report.reported_precoder.div_(2**0.5)

    _, dl, _ = _schedule(
        p,
        dl,
        torch.zeros(1, dtype=REAL),
        0,
        torch.full((1,), 1e-3),
        0,
        1,
    )

    assert int(dl.schedule.rank[0, 0, 0, 0]) == 2
    assert int(dl.schedule.mcs[0, 0, 0, 0]) == 1
    assert float(dl.schedule.tbs[0, 0, 0, 0]) == 1736.0


def test_lowest_mcs_is_written_and_committed_as_a_valid_transmission() -> None:
    dl, p = _state(num_ues=1), _params(num_ues=1)
    _orthogonal_report(dl, 0, rank=1, sinr=0.375, basis=0)
    _, dl, _ = _schedule(p, dl, torch.zeros(1, dtype=REAL), 0, torch.full((1,), 1e-3), 0, 1)
    assert dl.schedule.mcs[0, 0, 0, 0] == 0
    assert dl.schedule.tbs[0, 0, 0, 0] == 528
    process = int(dl.schedule.served_processes[0, 0, 0])
    assert dl.harq.mcs[0, process] == 0
    assert (dl.schedule.mcs[0, 0, 1:] == -1).all()


# --------------------------------------------------------------------------- #
# 8. NFB scheduling before payload commit
# --------------------------------------------------------------------------- #
def _finite_state(size_bits: int) -> tuple[_TestLinkState, _TestParams, FilePayloadState]:
    link, params = _state(num_ues=1, n_alloc=3), _params(num_ues=1, n_alloc=3, traffic_model=1)
    payload = FilePayloadState(1)
    payload.ingest(
        ArrivalSchedule((FileArrival(0, 0, 0.0, 0, size_bits, available_slot=0),), 10), 0
    )
    link.traffic.file_queues = payload
    link.traffic.file_size_remaining[0] = size_bits
    _rank1_all_allocations(link, 0, sinr=30.0, basis=0)
    return link, params, payload


def _schedule_finite(
    params: _TestParams, link: _TestLinkState, slot: int = 5
) -> PriorityResult[_Cell] | None:
    prepare_harq_for_scheduling(link.harq, range(1), slot, enabled=True)
    return _schedule_cell(
        params, link, torch.zeros(1, dtype=REAL), 0, 0, csi_report=link._test_report
    )


def _retain_finite_tb(
    link: _TestLinkState, process: int, allocation: int, payload_bits: int, rank: int = 1
) -> None:
    record_transmission(
        link.harq,
        0,
        process,
        slot=process,
        rank=rank,
        mcs=10,
        coded_tbs=1000 + process,
        payload_bits=payload_bits,
    )
    payload = link.traffic.payload_state
    assert payload is not None
    payload.commit(HarqTransmissionId(0, process, process), payload.select_payload(0, payload_bits))
    link.traffic.file_size_remaining[0] = payload.queued_bits(0)
    link.harq.num_attempts[0, process] = 1
    link.harq.retransmission_slots[0, process, 0] = 5
    link.harq.allocation_mask[0, process, allocation] = True


def test_nfb_scheduling_preserves_payload_until_final_commit() -> None:
    link, params, payload = _finite_state(100)
    before = payload.balance()

    _schedule_finite(params, link)

    assert payload.balance() == before
    assert link.traffic.file_size_remaining[0] == 100
    assert (link.schedule.served_ues[0, 0] == 0).all()
    tbs = float(link.schedule.tbs[0, 0, 0, 0])
    assert tbs > 100
    assert (link.schedule.tbs[0, 0, 0] == tbs).all()
    assert float(link.pf_average_tbs[0]) == pytest.approx(1e-3 + tbs)


@pytest.mark.parametrize("queued_bits,retries", [(0, 1), (100, 1), (0, 2)])
def test_nfb_due_retries_and_new_data_use_distinct_processes(
    queued_bits: int, retries: int
) -> None:
    link, params, payload = _finite_state(queued_bits + 100 * retries)
    for process in range(retries):
        _retain_finite_tb(link, process, allocation=2 * process, payload_bits=100)
    link.traffic.active_mask[0] = False
    before = payload.balance()

    _schedule_finite(params, link)

    assert payload.balance() == before
    for process in range(retries):
        allocation = 2 * process
        assert int(link.schedule.served_processes[0, 0, allocation]) == process
        assert int(link.schedule.mcs[0, 0, 0, allocation]) == 10
        assert float(link.schedule.tbs[0, 0, 0, allocation]) == 1000 + process
    if queued_bits:
        assert (link.schedule.served_processes[0, 0, 1:] == 1).all()
    else:
        idle = [allocation for allocation in range(3) if allocation not in range(0, 2 * retries, 2)]
        assert (link.schedule.served_ues[0, :, idle] == -1).all()
        assert float(link.pf_average_tbs[0]) == pytest.approx(1e-3)


@pytest.mark.parametrize("queued_bits", [0, 100])
def test_nfb_waits_without_due_retry_or_free_process(queued_bits: int) -> None:
    link, params, payload = _finite_state(400 + queued_bits)
    for process in range(N_PROC):
        _retain_finite_tb(link, process, allocation=0, payload_bits=100)
    before = payload.balance()

    _schedule_finite(params, link, slot=4)

    assert payload.balance() == before
    assert (link.schedule.served_ues == -1).all()


@pytest.mark.parametrize("reported_rank,retained_rank", [(1, 2), (2, 1)])
def test_nfb_retry_preserves_rank_when_the_report_changes(
    reported_rank: int, retained_rank: int
) -> None:
    link, params, _ = _finite_state(100)
    for layer in range(2):
        link._test_report.reported_precoder[0, layer, layer, :, 1] = 1
    assert link._test_report.reported_sinr is not None
    link._test_report.reported_sinr[0, :2, :, 1] = 30
    link._test_report.reported_rank[0] = reported_rank
    _retain_finite_tb(link, 0, allocation=0, payload_bits=100, rank=retained_rank)

    result = _schedule_finite(params, link)

    assert int(link.schedule.rank[0, 0, 0, 0]) == retained_rank
    precoder = link.tx_precoder[0, :, :, 0]
    assert (precoder[:, :retained_rank].abs().sum(dim=0) > 0).all()
    assert (precoder[:, retained_rank:] == 0).all()
    assert result is not None
    accumulated = result.policy_state.sinr_accum[0][0]
    assert accumulated is not None
    assert accumulated.shape == (1, retained_rank)
    assert (accumulated > 0).all()


@pytest.mark.parametrize("tracked", [False, True])
@pytest.mark.parametrize("field", ["rank", "mcs", "tbs"])
def test_retry_parameter_changes_are_rejected_with_or_without_payload_tracking(
    tracked: bool, field: str
) -> None:
    link, params, _ = _finite_state(100)
    _retain_finite_tb(link, 0, allocation=0, payload_bits=100)
    _schedule_finite(params, link)
    if not tracked:
        link.traffic.file_queues = None
    schedule = link.schedule
    schedule.payload_bits = torch.zeros_like(schedule.tbs)
    schedule.payload_bits[0, 0, 0, 0] = 100
    getattr(schedule, field)[0, 0, 0, 0] += 1
    cell = SimpleNamespace(link=link, payload_state=link.traffic.payload_state)

    greedy_algorithm._write_process_tbs(cast(_Cell, cell), 0, 0, 0, float(schedule.tbs[0, 0, 0, 0]))

    with pytest.raises(ValueError, match="preserve original rank, MCS"):
        commit_harq_schedule(link.harq, schedule, slot=5)


@pytest.mark.parametrize("entrypoint", ["direct", "factory"])
def test_multi_allocation_rolling_pf_rotation_is_bit_exact(entrypoint: str) -> None:
    """Pin allocation rotation, process identities, rates and final PF totals.

    Args:
        entrypoint: Direct policy or scheduler and link-adaptation factories.
    """
    link = _state(num_ues=2, n_alloc=4)
    params = _params(num_ues=2, n_alloc=4)
    _rank1_all_allocations(link, 0, sinr=30.0, basis=0)
    _rank1_all_allocations(link, 1, sinr=1.0, basis=0)

    if entrypoint == "direct":
        _, link, pf_average = _schedule(
            params,
            link,
            torch.zeros(2, dtype=REAL),
            0,
            torch.full((2,), 1e-3, dtype=REAL),
            0,
            1,
        )
    else:
        prepare_harq_for_scheduling(link.harq, range(2), 1, enabled=True)
        model = scheduler_model_from_params(params)
        adaptation = link_adaptation_model_from_params(params)
        model.schedule_cell(
            CellScheduleContext(
                params=params,
                link=link,
                serving_cell_ues=torch.zeros(2, dtype=REAL),
                cell=0,
                num_valid_slots=0,
                feedback=SchedulerFeedback(
                    {cast(CsiSource, params.dl_report_source): link._test_report}
                ),
                illa=adaptation.illa,
            )
        )
        commit_harq_schedule(link.harq, link.schedule, slot=1)
        pf_average = link.pf_average_tbs

    assert torch.equal(
        link.schedule.served_ues[0, 0],
        torch.tensor([0, 1, 0, 1], dtype=torch.long),
    )
    assert torch.equal(
        link.schedule.served_processes[0, 0],
        torch.tensor([0, 0, 0, 0], dtype=torch.long),
    )
    assert torch.equal(
        link.schedule.mcs[0, 0, 0],
        torch.tensor([15, 2, 15, 2], dtype=torch.long),
    )
    assert torch.equal(
        link.schedule.tbs[0, 0, 0],
        torch.tensor([17928.0, 2728.0, 17928.0, 2728.0], dtype=REAL),
    )
    assert torch.equal(
        pf_average,
        torch.tensor([17928.001, 2728.001], dtype=REAL),
    )


def test_olla_value_controls_pairing_at_the_current_decision_point() -> None:
    link = _state(num_ues=2)
    params = _params(num_ues=2)
    _orthogonal_report(link, 0, rank=1, sinr=30.0, basis=0)
    _orthogonal_report(link, 1, rank=1, sinr=30.0, basis=1)
    link.olla_offsets[:, 1] = 0.01

    _, link, pf_average = _schedule(
        params,
        link,
        torch.zeros(2, dtype=REAL),
        0,
        torch.full((2,), 1e-3, dtype=REAL),
        0,
        1,
    )

    assert torch.equal(
        link.schedule.served_ues[0, :, 0],
        torch.tensor([0, -1, -1, -1, -1, -1, -1, -1], dtype=torch.long),
    )
    assert torch.equal(
        link.schedule.tbs[0, 0, :, 0],
        torch.tensor([8968.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=REAL),
    )
    assert torch.equal(pf_average, torch.tensor([8968.001, 0.001], dtype=REAL))


def test_single_ue_without_supported_mcs_has_no_transport_block() -> None:
    dl, p = _state(num_ues=1), _params(num_ues=1)
    _orthogonal_report(dl, 0, rank=1, sinr=1e-12)
    initial_pf = dl.pf_average_tbs.clone()

    _schedule(p, dl, torch.zeros(1, dtype=REAL), 0, initial_pf.clone(), 0, 1)

    assert (dl.schedule.mcs == -1).all()
    assert (dl.schedule.tbs == 0).all()
    assert torch.equal(dl.pf_average_tbs, initial_pf)
    assert not dl.harq.process_occupied.any()

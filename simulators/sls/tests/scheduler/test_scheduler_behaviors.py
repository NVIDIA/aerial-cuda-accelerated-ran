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

"""Scheduler behavior characterization tests."""

from __future__ import annotations

from typing import cast

import torch

from _sim_params import sim_params
from aerial_sls.feedback.process import CsiSource, SchedulerFeedback, SchedulerReport
from aerial_sls.harq import commit_harq_schedule, prepare_harq_for_scheduling
from aerial_sls.link_adaptation import ILLA
from aerial_sls.scheduler.greedy import GreedyPfScheduler
from aerial_sls.scheduler.model import CellScheduleContext
from aerial_sls.sim_params import SimParams
from aerial_sls.state import init_link_state

from .test_scheduler import _TestLinkState

COMPLEX = torch.complex64
REAL = torch.float32


def _p(num_ues_cell: int) -> SimParams:
    return sim_params(
        num_tiers=0,
        num_ues_cell=num_ues_cell,
        num_slots=10,
        build_codebook=True,
        build_phy=True,
    )


def _set_rank1(dl: _TestLinkState, uu: int, port: int, n_alloc: int, sinr: float = 30.0) -> None:
    # report_bf_serv shape: (U, n_ports, max_ue_rank, n_alloc, max_ue_rank)
    # last dim is rank-1 index; for rank=1 → index 0.
    # Adapted from _orthogonal_report in tests/test_scheduler.py.
    n_ports = dl._test_report.reported_precoder.shape[1]
    v = torch.zeros(n_ports, dtype=COMPLEX)
    v[port % n_ports] = 1.0
    dl._test_report.reported_rank[uu] = 1
    dl.traffic.active_mask[uu] = True
    for ia in range(n_alloc):
        dl._test_report.reported_precoder[uu, :, 0, ia, 0] = v
        assert dl._test_report.reported_sinr is not None
        dl._test_report.reported_sinr[uu, 0, ia, 0] = sinr


def _state(p: SimParams) -> _TestLinkState:
    link = cast(_TestLinkState, init_link_state(p, "dl"))
    link._test_report = SchedulerReport(
        direction="dl",
        reported_precoder=torch.zeros(
            p.num_ues,
            p.num_antenna_ports_report,
            p.max_ue_rank,
            p.num_prbgs,
            p.max_ue_rank,
            dtype=COMPLEX,
        ),
        reported_rank=torch.ones(p.num_ues, dtype=torch.long),
        reported_sinr=torch.zeros(
            p.num_ues,
            p.max_ue_rank,
            p.num_prbgs,
            p.max_ue_rank,
            dtype=REAL,
        ),
    )
    return link


def _served(dl: _TestLinkState, icell: int = 0) -> set[int]:
    # served_ues shape: (C, maxNumUesMuMimo, n_alloc); holds 0-based UE ids, -1=empty.
    ids = [int(x) for x in dl.schedule.served_ues[icell, :, 0].tolist() if x != -1]
    return set(ids)


def _schedule(
    p: SimParams, dl: _TestLinkState, n_ues: int, scheduled_tbs: torch.Tensor, slot: int
) -> torch.Tensor:
    # serving_cell_ues all-zeros → every UE assigned to cell 0 (icell=0).
    serving = torch.zeros(n_ues, dtype=REAL)
    prepare_harq_for_scheduling(
        dl.harq, range(p.num_ues), slot, enabled=getattr(p.harq, "mode", "chase") != "off"
    )
    dl.pf_average_tbs.copy_(scheduled_tbs)
    GreedyPfScheduler().schedule_cell(
        CellScheduleContext(
            params=p,
            link=dl,
            serving_cell_ues=serving,
            cell=0,
            num_valid_slots=slot,
            feedback=SchedulerFeedback({cast(CsiSource, p.dl_report_source): dl._test_report}),
            illa=ILLA(),
        )
    )
    commit_harq_schedule(dl.harq, dl.schedule, slot=slot)
    return dl.pf_average_tbs


def test_pf_fairness_alternates_identical_ues() -> None:
    """PF fairness with IDENTICAL rank-1 beams (same port).

    Identical beams → gram matrix is rank-1 → rcond ≈ 0 → greedy.py (~line 534)
    rejects the near-singular pair, so only ONE UE is served per allocation.

    UE 0 is given a higher SINR (30 dB) than UE 1 (1 dB).  With equal initial
    PF accumulators UE 0 wins allocation 0 of slot 1 (higher TBS ⇒ better PF
    metric).  Across all 16 allocations the scheduler alternates UE 0 and UE 1
    (intra-slot PF balancing), so after slot 1 UE 0 has accumulated ~6× more
    TBS than UE 1.  In slot 2 the accumulated ratio flips the per-alloc metric:
    TBS1 / sched1 > TBS0 / sched0, so UE 1 wins allocation 0 of slot 2.
    """
    p = _p(3)
    n = p.num_ues
    dl = _state(p)
    # Both UEs point at port 0 → identical beams → rcond gate blocks co-scheduling.
    # Different SINRs ensure UE 0 accumulates more TBS in slot 1, tipping the
    # cross-slot PF metric so UE 1 wins allocation 0 in slot 2.
    _set_rank1(dl, 0, 0, p.num_prbgs, sinr=30.0)
    _set_rank1(dl, 1, 0, p.num_prbgs, sinr=1.0)
    sched = torch.full((n,), 1e-3, dtype=REAL)
    sched = _schedule(p, dl, n, sched, 1)
    first = _served(dl)

    # Competition is real only if exactly one of {UE0, UE1} is served in alloc 0.
    assert len(first & {0, 1}) == 1, (
        f"Expected exactly one of UE0/UE1 in slot 1 alloc 0 (identical beams "
        f"force competition via rcond gate), but got served={first}"
    )
    winner1 = (first & {0, 1}).pop()
    loser1 = 1 - winner1  # the other UE

    # Slot 2: carry sched (PF accumulator) forward — winner1's entry is now
    # larger because it accumulated more TBS across slot 1's allocations.
    # The scheduler clears the cell schedule at the start of each call.
    _schedule(p, dl, n, sched, 2)
    second = _served(dl)

    assert loser1 in second, (
        f"UE{winner1} won slot 1 alloc 0; expected UE{loser1} to win slot 2 "
        f"alloc 0 (UE{winner1} PF accumulator is now higher), but got {second}"
    )

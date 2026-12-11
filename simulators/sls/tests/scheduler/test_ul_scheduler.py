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

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from _sim_params import sim_params
from aerial_sls.feedback.process import SchedulerReport
from aerial_sls.feedback.srs import generate_user_feedback_ul
from aerial_sls.runtime import RuntimeContext
from aerial_sls.scheduler import ul_greedy
from aerial_sls.sim_params import SimParams
from aerial_sls.state import init_link_state

from .test_scheduler import _TestLinkState


def schedule_greedy_ul(
    p: SimParams,
    link: _TestLinkState,
    serving_cell_ssp: torch.Tensor,
    cell: int,
    scheduled_tbs: torch.Tensor,
    num_valid_slots: int,
    tx_powers: torch.Tensor,
    r_cov_ul: float,
    *,
    csi_report: SchedulerReport | None = None,
) -> tuple[SimParams, _TestLinkState, torch.Tensor]:
    link.pf_average_tbs.copy_(scheduled_tbs)
    ul_greedy.schedule_greedy_ul(
        p,
        link,
        serving_cell_ssp,
        cell,
        num_valid_slots,
        tx_powers,
        r_cov_ul,
        csi_report=link._test_report if csi_report is None else csi_report,
    )
    return p, link, link.pf_average_tbs


def _setup_with_feedback(
    num_ues_cell: int = 3, *, path_loss_db: float = 80.0
) -> tuple[SimParams, _TestLinkState, SchedulerReport]:
    p = sim_params(num_tiers=0, num_ues_cell=num_ues_cell)
    link = cast(_TestLinkState, init_link_state(p, "ul"))
    num_sc = p.num_prbgs * p.sched_alloc_size * 12
    generator = torch.Generator().manual_seed(17)
    reports = []
    for _ in range(p.num_ues):
        H = (
            torch.randn(p.num_tx, p.num_rx, num_sc, generator=generator)
            + 1j * torch.randn(p.num_tx, p.num_rx, num_sc, generator=generator)
        ).to(torch.complex64)
        r_cov = torch.ones(p.num_prbgs) * p.noise_floor_sc_ul
        reports.append(generate_user_feedback_ul(p, path_loss_db, H, r_cov, serving_cell=0))
    # Through the conversion, as a run does: the sounding stores its factors and
    # the selected view is masked out of them on the way to the scheduler.
    views = [SchedulerReport.from_report(report, direction="ul") for report in reports]
    csi_report = SchedulerReport(
        direction="ul",
        reported_precoder=torch.stack([view.reported_precoder for view in views]),
        reported_rank=torch.stack([view.reported_rank for view in views]),
        effective_channel=torch.stack(
            [cast(torch.Tensor, view.effective_channel) for view in views]
        ),
    )
    link._test_report = csi_report
    return p, link, csi_report


def test_pairing_keeps_harq_mcs_and_tbs(monkeypatch: pytest.MonkeyPatch) -> None:
    c = SimpleNamespace(
        runtime=RuntimeContext(device="cpu"),
        cell_ues=[0, 1],
        pf_average_tbs=torch.tensor([10.0, 5.0]),
        alpha=1.0,
        phy=None,
        target_bler=0.1,
        max_rank=1,
    )
    a = ul_greedy._UlAllocState()
    a.sched_idx = [0]
    a.sched_ri = [1]
    a.sched_mcs = [5]
    a.sched_tbs = [100.0]
    a.num_harqs = 1

    def candidate_mcs(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.tensor([7]), torch.tensor([50.0])

    monkeypatch.setattr("aerial_sls.scheduler.ul_greedy.ILLA.bler_to_mcs_to_tbs", candidate_mcs)
    score = ul_greedy._ul_score_candidate(cast(ul_greedy._UlCell, c), a, 1, 1, torch.zeros(4, 2))

    assert score == (20.0, [5, 7], [100.0, 50.0])


@pytest.mark.parametrize("mcs", [0, 5, 27])
def test_scheduler_reads_retransmission_from_common_harq_state(mcs: int) -> None:
    p, ul, report = _setup_with_feedback()
    process = ul.harq.reserve_process(0)
    assert process is not None
    ul.harq.allocation_mask[0, process, 0] = True
    ul.harq.rank[0, process] = 1
    report.reported_rank[0, 0] = 2
    ul.harq.mcs[0, process] = mcs
    ul.harq.coded_tbs[0, process] = 100

    schedule_greedy_ul(
        p,
        ul,
        torch.zeros(p.num_ues, dtype=torch.long),
        cell=0,
        scheduled_tbs=1e-3 * torch.ones(p.num_ues),
        num_valid_slots=0,
        tx_powers=torch.full((p.num_ues,), 23.0),
        r_cov_ul=p.noise_floor_sc_ul,
    )

    positions = (ul.schedule.served_ues[0, :, 0] == 0).nonzero(as_tuple=True)[0]
    assert positions.numel() == 1
    position = int(positions[0])
    assert int(ul.schedule.served_processes[0, position, 0]) == process
    assert int(ul.schedule.rank[0, 0, position, 0]) == 1
    assert int(ul.schedule.mcs[0, 0, position, 0]) == mcs
    assert float(ul.schedule.tbs[0, 0, position, 0]) == 100


def test_scheduler_uses_the_passed_csi_report() -> None:
    p, ul, original = _setup_with_feedback()
    assert original.effective_channel is not None
    report = SchedulerReport(
        direction="ul",
        reported_precoder=original.reported_precoder.clone(),
        reported_rank=original.reported_rank.clone(),
        effective_channel=original.effective_channel.clone(),
    )
    original.reported_precoder.zero_()
    original.effective_channel.zero_()
    original.reported_rank.zero_()
    ul.pf_average_tbs.fill_(1e-3)

    ul_greedy.schedule_greedy_ul(
        p,
        ul,
        torch.zeros(p.num_ues, dtype=torch.long),
        cell=0,
        num_valid_slots=0,
        tx_powers=torch.full((p.num_ues,), 23.0),
        r_cov_ul=p.noise_floor_sc_ul,
        csi_report=report,
    )

    assert float(ul.tx_precoder.abs().max()) > 0.0


@pytest.mark.parametrize("num_ues_cell,path_loss_db", [(1, 80.0), (3, 110.0)])
def test_bf_ue_holds_reported_tx_bf_at_the_scheduled_rank(
    num_ues_cell: int, path_loss_db: float
) -> None:
    """``BfUe`` = ``reportTxBfServ(:,1:schedRi,:,ialloc)`` (scheduler line 454).

    Per-PRB UE Tx BF, columns beyond the scheduled rank left zero, and nothing
    written for an unfilled layer slot.

    Args:
        num_ues_cell: UEs per cell in the deterministic feedback fixture.
        path_loss_db: Link attenuation in dB applied by the sounding generator.
    """
    p, ul, report = _setup_with_feedback(num_ues_cell, path_loss_db=path_loss_db)
    serving_cell_ssp = torch.zeros(p.num_ues, dtype=torch.long)
    p, ul, _ = schedule_greedy_ul(
        p,
        ul,
        serving_cell_ssp,
        cell=0,
        scheduled_tbs=1e-3 * torch.ones(p.num_ues),
        num_valid_slots=0,
        tx_powers=torch.full((p.num_ues,), 23.0),
        r_cov_ul=p.noise_floor_sc_ul,
    )
    assert float(ul.tx_precoder.abs().max()) > 0.0, "scenario must schedule someone"
    served = ul.schedule.served_ues[0]
    occupied = served != -1
    assert bool(occupied.any())
    assert bool(((served[occupied] >= 0) & (served[occupied] < p.num_ues)).all())
    assert bool((ul.schedule.served_processes[0][occupied] == -1).all())
    assert bool((ul.schedule.tbs[0, 0][occupied] > 0).all())

    for ialloc in range(p.num_prbgs):
        for pos in range(p.max_num_ues_mu_mimo):
            ue = int(ul.schedule.served_ues[0, pos, ialloc].item())
            slot = ul.tx_precoder[0, :, :, :, pos, ialloc]
            if ue < 0:
                assert float(slot.abs().max()) == 0.0
                continue
            ri = int(ul.schedule.rank[0, 0, pos, ialloc])
            mcs = int(ul.schedule.mcs[0, 0, pos, ialloc])
            assert 1 <= ri <= p.max_ue_rank
            assert p.phy is not None
            assert 0 <= mcs < p.phy.mcs_table.shape[0]
            assert float(ul.schedule.tbs[0, 0, pos, ialloc]) == float(p.phy.tbs[mcs, ri - 1, 0])
            assert torch.equal(slot[:, :ri], report.reported_precoder[ue, :, :ri, :, ialloc])
            assert float(slot[:, ri:].abs().sum()) == 0.0


def test_scheduler_only_serves_ues_attached_to_the_cell() -> None:
    p, ul, _ = _setup_with_feedback(1)
    serving_cell = torch.arange(p.num_ues)

    schedule_greedy_ul(
        p,
        ul,
        serving_cell,
        cell=1,
        scheduled_tbs=torch.ones(p.num_ues),
        num_valid_slots=0,
        tx_powers=torch.full((p.num_ues,), 23.0),
        r_cov_ul=p.noise_floor_sc_ul,
    )

    served = ul.schedule.served_ues[1]
    occupied = served[served >= 0]
    assert occupied.numel() > 0
    assert set(occupied.tolist()) == {1}


def test_scheduler_prefers_lower_pf_average_for_equal_reports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p, ul, report = _setup_with_feedback(1)
    p.max_num_ues_mu_mimo = 1
    monkeypatch.setattr(ul_greedy.torch, "randperm", torch.arange)
    report.reported_precoder[1].copy_(report.reported_precoder[0])
    assert report.effective_channel is not None
    report.effective_channel[1].copy_(report.effective_channel[0])
    report.reported_rank[1].copy_(report.reported_rank[0])

    schedule_greedy_ul(
        p,
        ul,
        torch.tensor([0, 0, 1]),
        cell=0,
        scheduled_tbs=torch.tensor([1000.0, 1.0, 1.0]),
        num_valid_slots=0,
        tx_powers=torch.full((p.num_ues,), 23.0),
        r_cov_ul=p.noise_floor_sc_ul,
    )

    assert int(ul.schedule.served_ues[0, 0, 0]) == 1


def test_scheduler_reads_common_harq_state_without_mutating_it() -> None:
    p, ul, _ = _setup_with_feedback(1)
    process = ul.harq.reserve_process(0)
    assert process is not None
    ul.harq.allocation_mask[0, process, 0] = True
    ul.harq.mcs[0, process] = 5
    ul.harq.coded_tbs[0, process] = 100
    fields = (
        "process_occupied",
        "allocation_mask",
        "num_attempts",
        "retransmission_slots",
        "rank",
        "mcs",
        "coded_tbs",
        "payload_bits",
    )
    before = {field: getattr(ul.harq, field).clone() for field in fields}

    schedule_greedy_ul(
        p,
        ul,
        torch.tensor([0, 1, 2]),
        cell=0,
        scheduled_tbs=torch.ones(p.num_ues),
        num_valid_slots=0,
        tx_powers=torch.full((p.num_ues,), 23.0),
        r_cov_ul=p.noise_floor_sc_ul,
    )

    for field, expected in before.items():
        assert torch.equal(getattr(ul.harq, field), expected)


def test_scheduler_respects_user_and_layer_limits_per_allocation() -> None:
    p, ul, _ = _setup_with_feedback(1)

    schedule_greedy_ul(
        p,
        ul,
        torch.zeros(p.num_ues, dtype=torch.long),
        cell=0,
        scheduled_tbs=torch.ones(p.num_ues),
        num_valid_slots=0,
        tx_powers=torch.full((p.num_ues,), 23.0),
        r_cov_ul=p.noise_floor_sc_ul,
    )

    for allocation in range(p.num_prbgs):
        served = ul.schedule.served_ues[0, :, allocation] >= 0
        assert int(served.sum()) <= p.max_num_ues_mu_mimo
        positions = served.nonzero(as_tuple=True)[0]
        layers = ul.schedule.rank[0, :, positions, allocation].sum()
        assert int(layers) <= p.num_tx

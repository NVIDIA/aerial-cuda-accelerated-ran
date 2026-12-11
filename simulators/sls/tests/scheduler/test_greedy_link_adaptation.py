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

"""Greedy transmission estimates follow the completed group on each PRBG."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
import torch

from aerial_sls.feedback.codebook import build_codebooks, flatten_for_search
from aerial_sls.feedback.csirs import generate_user_feedback_prbg
from aerial_sls.feedback.process import (
    CsiSource,
    FeedbackProcess,
    SchedulerReport,
    merge_feedback_reports,
)
from aerial_sls.harq import commit_harq_schedule, prepare_harq_for_scheduling
from aerial_sls.harq.transmission import record_transmission
from aerial_sls.link_adaptation import ILLA
from aerial_sls.phy.eesm import eesm_tx
from aerial_sls.phy.mmse import mmse_irc
from aerial_sls.scheduler.greedy.algorithm import _Cell
from aerial_sls.scheduler.model import PriorityResult

from .test_scheduler import (
    _orthogonal_report,
    _params,
    _schedule_cell,
    _state,
    _TestLinkState,
    _TestParams,
)

COMPLEX = torch.complex64
REAL = torch.float32


def _scene(
    gains: Sequence[float], *, allocations: int = 1, rank: int = 1
) -> tuple[_TestParams, _TestLinkState]:
    params = _params(num_ues=len(gains), n_alloc=allocations)
    link = _state(num_ues=len(gains), n_alloc=allocations)
    for ue, gain in enumerate(gains):
        _orthogonal_report(link, ue, rank=rank, sinr=gain, basis=ue * rank)
    report = link._test_report
    report.reported_precoder.div_(rank**0.5)
    for name in ("reported_precoder", "reported_sinr"):
        value = getattr(report, name)
        value.copy_(value[..., :1, :].expand_as(value).clone())
    return params, link


def _run(params: _TestParams, link: _TestLinkState) -> PriorityResult[_Cell] | None:
    prepare_harq_for_scheduling(link.harq, range(params.num_ues), 1, enabled=True)
    result = _schedule_cell(
        params,
        link,
        torch.zeros(params.num_ues, dtype=REAL),
        0,
        0,
        csi_report=link._test_report,
    )
    commit_harq_schedule(link.harq, link.schedule, slot=1)
    return result


def _samples(
    result: PriorityResult[_Cell] | None, ue: int, process_position: int = 0
) -> torch.Tensor | None:
    assert result is not None
    row = result.queue_order.index(ue)
    return result.policy_state.sinr_accum[row][process_position]


def _pending(
    params: _TestParams, link: _TestLinkState, ue: int, *, rank: int = 1, mcs: int = 0
) -> None:
    assert params.phy is not None
    tbs = float(params.phy.tbs[mcs, rank - 1, 0])
    record_transmission(
        link.harq,
        ue,
        0,
        slot=0,
        rank=rank,
        mcs=mcs,
        coded_tbs=tbs,
        payload_bits=tbs,
    )
    link.harq.num_attempts[ue, 0] = 1
    link.harq.retransmission_slots[ue, 0, 0] = 1
    link.harq.allocation_mask[ue, 0, 0] = True


@pytest.mark.parametrize("su_weight", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("rank", [1, 2])
def test_all_members_use_final_power_sharing_and_mu_olla_once(su_weight: float, rank: int) -> None:
    """Orthogonal members receive half their reported power when paired.

    Args:
        su_weight: OLLA weight for the initial single-user estimates.
        rank: Reported and scheduled layer count per UE.
    """
    params, link = _scene((30.0, 20.0), allocations=4, rank=rank)
    link.olla_offsets[:, 0] = su_weight
    link.olla_offsets[:, 1] = 1.5
    result = _run(params, link)

    assert bool((link.schedule.served_ues[0, :2] >= 0).all())
    for ue, gain in enumerate((30.0, 20.0)):
        expected = torch.full((4, rank), gain * 1.5 / 2, dtype=REAL)
        torch.testing.assert_close(_samples(result, ue), expected)
        assert params.phy is not None
        mcs = ILLA().select_mcs(eesm_tx(expected, params.phy.eesm_tables, 4), 0.1)
        hits = link.schedule.served_ues[0] == ue
        assert bool((link.schedule.mcs[0, 0][hits] == mcs).all())
        assert bool((link.schedule.tbs[0, 0][hits] == params.phy.tbs[mcs, rank - 1, 3]).all())


def test_rank_two_single_user_restores_reported_power_before_olla() -> None:
    """A rank-two report at unit total power retains its per-layer SINR."""
    params, link = _scene((30.0,), rank=2)
    link.olla_offsets[0, 0] = 0.5
    result = _run(params, link)

    assert result is not None
    assert result.policy_state.h_sel is not None
    channel = result.policy_state.h_sel[0, 0, :, :2, 1]
    torch.testing.assert_close(channel.abs().square().sum(0), torch.full((2,), 60.0, dtype=REAL))
    torch.testing.assert_close(_samples(result, 0), torch.full((1, 2), 15.0, dtype=REAL))


@pytest.mark.parametrize("source", ["csirs", "perfect"])
@pytest.mark.parametrize("rank", [1, 2])
@pytest.mark.parametrize("retransmission", [False, True])
def test_generated_feedback_predicts_receiver_power(
    source: CsiSource, rank: int, retransmission: bool
) -> None:
    params, link = _params(num_ues=1), _state(num_ues=1)
    params.dl_report_source = source
    params.num_rx = 2
    params.sinr_gap_cqi_db = 0.0
    params.size_fft = params.n_freq = params.freq_samples_per_prbg = 1
    params.scheduler_allocation_size_rbs = 16
    params.freq_granularity = "prbg"
    params.codebooks = build_codebooks(n1=2, n2=1, o1=4, o2=4)
    modes = flatten_for_search(params.codebooks.rank2, 2)[:, :, 0] * 2**0.5
    channel = (30**0.5 * modes.mH).reshape(1, 1, 2, 4)
    report = generate_user_feedback_prbg(
        0,
        params,
        torch.zeros(1, dtype=REAL),
        channel,
        torch.ones(1, dtype=REAL),
        0,
        process=FeedbackProcess(source, rank, 1, 0, ("D",)),
        previous_rank=rank,
    )
    merged = merge_feedback_reports(None, {0: report}, source=source, slot=-1, num_ues=1)
    link._test_report = SchedulerReport.from_report(merged, direction="dl")
    if retransmission:
        _pending(params, link, 0, rank=rank)

    result = _run(params, link)

    assert int(report.reported_rank) == rank
    precoder = link.tx_precoder[0, :, :rank, 0]
    received = mmse_irc(channel[0, 0] @ precoder, torch.eye(2, dtype=COMPLEX))
    torch.testing.assert_close(_samples(result, 0), received.reshape(1, rank))
    assert params.phy is not None
    mcs = ILLA().select_mcs(eesm_tx(received.reshape(1, rank), params.phy.eesm_tables, 1), 0.1)
    assert int(link.schedule.mcs[0, 0, 0, 0]) == (0 if retransmission else mcs)


def test_third_member_rescores_both_existing_members() -> None:
    """A second accepted addition replaces both earlier members' current samples."""
    params, link = _scene((30.0, 30.0, 30.0), allocations=2)
    result = _run(params, link)

    assert bool((link.schedule.served_ues[0, :3] >= 0).all())
    for ue in range(3):
        torch.testing.assert_close(_samples(result, ue), torch.full((2, 1), 10.0, dtype=REAL))


def test_addition_is_rejected_when_existing_member_loss_exceeds_candidate_gain() -> None:
    """A supported candidate is rejected when the updated total PF score falls."""
    params, link = _scene((30.0, 1.0))
    result = _run(params, link)

    assert params.phy is not None
    pair_mcs = [
        ILLA().select_mcs(eesm_tx(torch.tensor([[q]], dtype=REAL), params.phy.eesm_tables, 1), 0.1)
        for q in (15.0, 0.5)
    ]
    assert all(mcs >= 0 for mcs in pair_mcs)
    assert params.phy.tbs[pair_mcs, 0, 0].sum() < link.schedule.tbs[0, 0, 0, 0]
    assert link.schedule.served_ues[0, :2, 0].tolist() == [0, -1]
    torch.testing.assert_close(_samples(result, 0), torch.tensor([[30.0]], dtype=REAL))
    assert _samples(result, 1) is None


def test_new_group_replaces_only_current_prbg_samples() -> None:
    """Pairing on the second PRBG preserves the first PRBG's single-user SINR."""
    params, link = _scene((30.0, 20.0), allocations=2)
    link.pf_average_tbs.fill_(1e6)
    beams = link._test_report.reported_precoder
    beams[1, :, :, 0, :] = beams[0, :, :, 0, :]
    result = _run(params, link)

    assert link.schedule.served_ues[0, :2].tolist() == [[0, 0], [-1, 1]]
    torch.testing.assert_close(_samples(result, 0), torch.tensor([[30.0], [15.0]], dtype=REAL))
    torch.testing.assert_close(_samples(result, 1), torch.tensor([[10.0]], dtype=REAL))


@pytest.mark.parametrize("later_sinr", [0.8, 0.1])
def test_single_user_mcs_uses_all_allocations(later_sinr: float) -> None:
    """A later single-user allocation does not overwrite MCS using that PRBG alone."""
    params, link = _scene((30.0,), allocations=2)
    assert link._test_report.reported_sinr is not None
    link._test_report.reported_sinr[0, 0, 1, 0] = later_sinr
    result = _run(params, link)
    expected = torch.tensor([[30.0], [later_sinr]], dtype=REAL)
    assert params.phy is not None
    mcs = ILLA().select_mcs(eesm_tx(expected, params.phy.eesm_tables, 2), 0.1)
    last_only = ILLA().select_mcs(eesm_tx(expected[-1:], params.phy.eesm_tables, 1), 0.1)

    assert mcs != last_only
    torch.testing.assert_close(_samples(result, 0), expected)
    assert link.schedule.mcs[0, 0, 0].tolist() == [mcs, mcs]


def test_seed_order_uses_accumulated_rates() -> None:
    """Earlier samples can make the weaker current PRBG the better PF choice."""
    params, link = _scene((30.0, 0.1), allocations=2)
    link.pf_average_tbs.fill_(1e6)
    report = link._test_report
    report.reported_precoder[1].copy_(report.reported_precoder[0])
    assert report.reported_sinr is not None
    report.reported_sinr[:, 0, 1, 0] = torch.tensor([0.8, 1.0], dtype=REAL)

    result = _run(params, link)

    assert link.schedule.served_ues[0, 0].tolist() == [0, 0]
    assert bool((link.schedule.served_ues[0, 1:] == -1).all())
    torch.testing.assert_close(_samples(result, 0), torch.tensor([[30.0], [0.8]], dtype=REAL))
    assert _samples(result, 1) is None


def test_mcs_zero_remains_a_valid_mu_choice() -> None:
    """The lowest supported MCS can improve the group PF metric."""
    params, link = _scene((0.8, 0.8))
    _run(params, link)

    assert link.schedule.served_ues[0, :2, 0].tolist() == [0, 1]
    assert link.schedule.mcs[0, 0, :2, 0].tolist() == [0, 0]
    assert bool((link.schedule.tbs[0, 0, :2, 0] > 0).all())


@pytest.mark.parametrize("mcs", [0, 15])
def test_harq_retained_mcs_controls_admission_without_being_changed(mcs: int) -> None:
    """New data may join only if the retained retransmission MCS remains supported.

    Args:
        mcs: Retained MCS that is feasible either with or without the new UE.
    """
    params, link = _scene((30.0, 30.0))
    _pending(params, link, 0, mcs=mcs)
    retained_tbs = link.harq.coded_tbs[0, 0].clone()
    _run(params, link)

    assert link.schedule.served_ues[0, :2, 0].tolist() == [0, 1 if mcs == 0 else -1]
    assert link.schedule.mcs[0, 0, 0, 0] == mcs
    assert link.schedule.tbs[0, 0, 0, 0] == retained_tbs
    assert link.harq.mcs[0, 0] == mcs
    assert link.harq.coded_tbs[0, 0] == retained_tbs


def test_forced_harq_group_uses_joint_sinr_without_new_data() -> None:
    """A group containing only retransmissions still includes shared-power losses."""
    params, link = _scene((30.0, 20.0), rank=2)
    for ue in range(2):
        _pending(params, link, ue, rank=2)
    link.olla_offsets[:, 0] = 0.5
    link.olla_offsets[:, 1] = 1.5
    result = _run(params, link)

    for ue, gain in enumerate((30.0, 20.0)):
        torch.testing.assert_close(
            _samples(result, ue), torch.full((1, 2), gain * 1.5 / 2, dtype=REAL)
        )

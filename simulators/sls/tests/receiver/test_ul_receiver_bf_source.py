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

"""The UL receiver must beamform with the BF the *scheduler* committed.

The receiver uses the beamformer committed by the scheduler for this slot.
It can differ from the UE's latest report if feedback changes between
scheduling and reception, so each test forces the two apart.

Each test is paired with a control that perturbs the committed beamformer: without it
"unchanged post-SINR" would also be satisfied by a receiver that ignored the BF
altogether.
"""

from __future__ import annotations

import torch

from _sim_params import sim_params
from aerial_sls.feedback.process import CsiFeedbackReport, SchedulerReport
from aerial_sls.feedback.srs import generate_user_feedback_ul_batched
from aerial_sls.receiver.ul_receive import receiver_cell_ul
from aerial_sls.scheduler.ul_greedy import schedule_greedy_ul
from aerial_sls.sim_params import SimParams
from aerial_sls.state import LinkState, init_link_state

# Loss high enough to keep the post-MMSE SINR in a sane range (R_cov_cell is zero
# here, so the noise floor alone sets it) and the MMSE solve well conditioned.
RANGE_LOSS_DB = 150.0
TX_POWER_DBM = 23.0


def _scenario() -> tuple[SimParams, LinkState, CsiFeedbackReport]:
    """Deterministic (params, state) with one cell scheduled and BF committed."""
    p = sim_params(num_tiers=0, num_ues_cell=3)
    ul = init_link_state(p, "ul")
    num_sc = p.num_prbgs * p.sched_alloc_size * 12
    g = torch.Generator().manual_seed(3)
    H = torch.complex(
        torch.randn(p.num_ues, p.num_tx, p.num_rx, num_sc, generator=g),
        torch.randn(p.num_ues, p.num_tx, p.num_rx, num_sc, generator=g),
    )
    report = generate_user_feedback_ul_batched(
        p,
        torch.full((p.num_ues,), RANGE_LOSS_DB, dtype=torch.float64),
        H,
        torch.full((p.num_ues, p.num_prbgs), p.noise_floor_sc_ul),
    )
    torch.manual_seed(0)  # alloc_vec = randperm(numSchedulerAllocations)
    ul.pf_average_tbs.fill_(1e-3)
    schedule_greedy_ul(
        p,
        ul,
        torch.zeros(p.num_ues, dtype=torch.long),
        cell=0,
        num_valid_slots=0,
        tx_powers=torch.full((p.num_ues,), TX_POWER_DBM),
        r_cov_ul=p.noise_floor_sc_ul,
        csi_report=SchedulerReport.from_report(report, direction="ul"),
    )
    return p, ul, report


def _scheduled_slots(p: SimParams, ul: LinkState) -> list[tuple[int, int, int, int]]:
    """``(alloc, pos, ue, rank)`` for every filled layer slot of cell 0."""
    out = []
    for ia in range(p.num_prbgs):
        for pos in range(p.max_num_ues_mu_mimo):
            ue = int(ul.schedule.served_ues[0, pos, ia].item())
            if ue >= 0:
                out.append((ia, pos, ue, max(int(ul.schedule.rank[0, 0, pos, ia].item()), 1)))
    return out


def _receive(p: SimParams, ul: LinkState) -> torch.Tensor:
    """Run the cell-0 receiver on a fixed synthetic channel; return post-SINR [dB]."""
    num_sc = p.num_prbgs * p.sched_alloc_size * 12
    g = torch.Generator().manual_seed(7)
    H_mat = torch.complex(
        torch.randn(p.num_tx, p.num_rx, num_sc, p.num_ues, generator=g),
        torch.randn(p.num_tx, p.num_rx, num_sc, p.num_ues, generator=g),
    )
    _, _, _, post_sinr_lin = receiver_cell_ul(
        p,
        ul,
        slot=0,
        user_tbs=torch.zeros(p.num_ues),
        serving_cell=0,
        range_loss_ul=torch.full((p.num_cells, p.num_ues), RANGE_LOSS_DB),
        H_mat=H_mat,
        ues_cell=list(range(p.num_ues)),
        R_cov_cell=torch.zeros(p.num_tx, p.num_tx, num_sc, dtype=torch.complex64),
        tx_powers=torch.full((p.num_ues,), TX_POWER_DBM),
        generator=torch.Generator().manual_seed(11),
    )
    return post_sinr_lin


def _other_bf(shape: torch.Tensor) -> torch.Tensor:
    """A different, non-degenerate BF of the same shape (unit-norm over antennas)."""
    g = torch.Generator().manual_seed(99)
    v = torch.complex(
        torch.randn(shape.shape, generator=g, dtype=shape.real.dtype),
        torch.randn(shape.shape, generator=g, dtype=shape.real.dtype),
    ).to(shape.dtype)
    return v / v.norm(dim=0, keepdim=True)


def _finite(post: torch.Tensor) -> torch.Tensor:
    return post[post.isfinite()]


def test_scenario_is_reproducible_and_non_trivial() -> None:
    """Guard the fixture: the runs compared below must differ only by the mutation."""
    p_a, ul_a, _ = _scenario()
    p_b, ul_b, _ = _scenario()
    assert torch.equal(ul_a.schedule.served_ues, ul_b.schedule.served_ues)
    assert torch.equal(ul_a.tx_precoder, ul_b.tx_precoder)
    slots = _scheduled_slots(p_a, ul_a)
    assert slots, "scenario must schedule at least one UE"
    assert any(rank >= 2 for *_, rank in slots), "need a rank-2 UE to exercise truncation"
    assert torch.equal(_finite(_receive(p_a, ul_a)), _finite(_receive(p_b, ul_b)))


def test_scheduling_copies_source_beams_before_receiver_consumes_the_snapshot() -> None:
    p, link, report = _scenario()
    slots = _scheduled_slots(p, link)
    assert slots
    snapshot = link.tx_precoder.clone()
    for allocation, position, ue, rank in slots:
        assert report.singular_vectors is not None
        torch.testing.assert_close(
            snapshot[0, :, :rank, :, position, allocation],
            report.singular_vectors[ue, :, :rank, :, allocation],
        )
    before_raw = _receive(p, link)
    scheduled = before_raw.isfinite()
    assert bool(scheduled.any())
    before = before_raw[scheduled]
    assert report.singular_vectors is not None
    report.singular_vectors.zero_()
    assert torch.count_nonzero(report.singular_vectors) == 0
    torch.testing.assert_close(link.tx_precoder, snapshot)
    torch.testing.assert_close(_finite(_receive(p, link)), before)
    link.tx_precoder.zero_()
    after_raw = _receive(p, link)
    assert torch.equal(after_raw.isfinite(), scheduled)
    after = after_raw[scheduled]
    assert bool((before > 0).all())
    assert torch.count_nonzero(after) == 0


def test_post_sinr_does_depend_on_the_scheduled_bf() -> None:
    """Control for the test above: perturbing ``bss.bf_ue`` *must* move the SINR."""
    p, ul, _ = _scenario()
    base = _finite(_receive(p, ul))

    p, ul, _ = _scenario()
    for ia, pos, _ue, rank in _scheduled_slots(p, ul):
        slot = ul.tx_precoder[0, :, :rank, :, pos, ia]
        ul.tx_precoder[0, :, :rank, :, pos, ia] = _other_bf(slot)
    got = _finite(_receive(p, ul))

    assert base.shape == got.shape
    assert not torch.allclose(base, got, rtol=1e-6, atol=0.0), (
        "post-SINR is insensitive to bss.bf_ue — the assembly is not reading it"
    )


def test_rank_dropping_report_refresh_does_not_starve_a_scheduled_stream() -> None:
    """The HARQ case, in miniature.

    A retransmission is held at its original rank while feedback keeps refreshing.
    A refresh that reports rank 1 zeroes column 2 of ``report_tx_bf_serv``; reading
    that would hand the receiver a null BF for a stream the scheduler still expects
    to carry data. ``BfUe`` froze the rank-2 BF, so the SINR is untouched.
    """
    p, ul, _ = _scenario()
    base = _finite(_receive(p, ul))

    p, ul, report = _scenario()
    truncated = 0
    for ia, _pos, ue, rank in _scheduled_slots(p, ul):
        if rank >= 2:
            assert report.singular_vectors is not None
            report.singular_vectors[ue, :, 1:, :, ia] = 0
            truncated += 1
    assert truncated, "scenario must contain a rank-2 scheduled UE"
    assert torch.equal(base, _finite(_receive(p, ul)))

    # Same truncation applied to the committed BF instead: the stream really does die.
    p, ul, _ = _scenario()
    for ia, pos, _ue, rank in _scheduled_slots(p, ul):
        if rank >= 2:
            ul.tx_precoder[0, :, 1:, :, pos, ia] = 0
    starved = _finite(_receive(p, ul))
    assert float(starved.max()) < float(base.max()), (
        "zeroing the committed rank-2 BF must cost post-SINR"
    )

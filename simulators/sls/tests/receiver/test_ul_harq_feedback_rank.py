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

"""UL CSI regeneration for a UE that is retransmitting (``harq.retx_csi_rank``).

Chase combining accumulates SINR across rounds and is only meaningful while the layer count is
constant, so a rank that moves mid-episode combines SINRs from transmissions
that carried different numbers of layers.

``retx_csi_rank = "locked"`` (the default here) refreshes the beamformer against
the current channel but pins the rank. ``"free"`` re-selects the rank at each
feedback report and is supported only with HARQ off, when there are no retransmissions.
"""

from __future__ import annotations

import pytest
import torch

from _sim_params import sim_params
from aerial_sls import Channel, Csi, Harq, Phy, Scene, Scheduler, Traffic
from aerial_sls.api._params_builder import build_params
from aerial_sls.feedback.process import CsiFeedbackReport, SchedulerReport
from aerial_sls.feedback.srs import generate_user_feedback_ul_batched
from aerial_sls.sim_params import SimParams
from aerial_sls.state import LinkState, init_link_state


def _p(retx_csi_rank: str = "locked") -> SimParams:
    return sim_params(num_tiers=0, num_ues_cell=2, max_ue_rank=2, retx_csi_rank=retx_csi_rank)


def _channel(p: SimParams, *, seed: int, scale: float = 1.0) -> torch.Tensor:
    """``(num_bs_rx, num_ue_tx, total_sc, num_ues)`` non-zero synthetic channel."""
    total_sc = p.num_prbgs * p.sched_alloc_size * 12
    g = torch.Generator().manual_seed(seed)
    shape = (p.num_tx, p.num_rx, total_sc, p.num_ues)
    re = torch.randn(*shape, generator=g)
    im = torch.randn(*shape, generator=g)
    return scale * torch.complex(re, im)


def _regen(p: SimParams, ul: LinkState, H: torch.Tensor, *, islot: int = 1) -> CsiFeedbackReport:
    locked_rank = ul.harq.rank_by_allocation() if p.harq.retx_csi_rank == "locked" else None
    return generate_user_feedback_ul_batched(
        p,
        torch.full((p.num_ues,), -90.0, dtype=torch.float64),
        H.permute(3, 0, 1, 2),
        p.noise_floor_sc_ul * torch.ones(p.num_ues, p.num_prbgs, dtype=H.real.dtype),
        locked_rank,
        slot=islot,
    )


def _put_in_harq(ul: LinkState, ue: int, i_prbg: int, rank: int) -> None:
    """Mark ``ue`` as retransmitting in ``i_prbg`` at ``rank``, as the NACK path does."""
    process = ul.harq.reserve_process(ue)
    assert process is not None
    ul.harq.allocation_mask[ue, process, i_prbg] = True
    ul.harq.rank[ue, process] = rank


# --------------------------------------------------------------------------- #
# locked (default)
# --------------------------------------------------------------------------- #
def test_default_harq_pins_the_original_rank_while_other_allocations_select_freely() -> None:
    """A retransmitting allocation keeps its rank; the others still select freely."""
    p = build_params(
        scene=Scene(num_tiers=0, num_ues_cell=2),
        channel=Channel(),
        csi=Csi(type="srs", max_rank=2),
        harq=Harq(),
        scheduler=Scheduler(),
        traffic=Traffic(),
        phy=Phy(),
        duplex="FDD",
        direction="ul",
    )
    assert p.harq.retx_csi_rank == "locked"
    ul = init_link_state(p, "ul")
    H = _channel(p, seed=1)

    # Seed every UE/allocation with freely-chosen feedback.
    _regen(p, ul, H)

    # Put UE 0 into HARQ on allocation 0 at rank 1, then regenerate against a
    # stronger channel that free selection would answer with rank 2.
    H2 = _channel(p, seed=2, scale=50.0)
    _put_in_harq(ul, ue=0, i_prbg=0, rank=1)
    report = _regen(p, ul, H2)

    # What free selection produces on H2, for comparison.
    ul_free = init_link_state(p, "ul")
    free_report = _regen(p, ul_free, H2)

    assert report.reported_rank[0, 0] == 1, "retransmitting allocation must keep its rank"
    # Every other allocation of the same UE selects freely.
    assert torch.equal(report.reported_rank[0, 1:], free_report.reported_rank[0, 1:])
    # As does a UE that is not retransmitting at all.
    assert torch.equal(report.reported_rank[1], free_report.reported_rank[1])


def test_locked_still_refreshes_the_beamformer() -> None:
    """The point of locking only the rank: BF must track the current channel.

    The previous behaviour skipped a retransmitting UE outright, so its reported
    BF went stale for the whole HARQ episode.
    """
    p = _p("locked")
    ul = init_link_state(p, "ul")

    before_report = _regen(p, ul, _channel(p, seed=3))
    _put_in_harq(ul, ue=0, i_prbg=0, rank=1)
    assert before_report.singular_vectors is not None
    before = before_report.singular_vectors[0, :, :1, :, 0].clone()

    after_report = _regen(p, ul, _channel(p, seed=4))
    assert after_report.singular_vectors is not None
    after = after_report.singular_vectors[0, :, :1, :, 0]

    assert not torch.allclose(before, after, rtol=1e-9, atol=0.0), (
        "a locked rank must not stop the beamformer being refreshed"
    )


def test_locked_reports_the_pinned_rank_not_the_best_one() -> None:
    """Pinning to rank 1 must hold even when rank 2 scores better."""
    p = _p("locked")
    ul = init_link_state(p, "ul")
    H = _channel(p, seed=5, scale=100.0)  # high SNR: rank 2 is the free choice

    report = _regen(p, ul, H)
    if int(report.reported_rank[0, 0]) != 2:
        pytest.skip("channel did not free-select rank 2; nothing to distinguish")

    ul2 = init_link_state(p, "ul")
    _put_in_harq(ul2, ue=0, i_prbg=0, rank=1)
    report2 = _regen(p, ul2, H)
    assert int(report2.reported_rank[0, 0]) == 1


def test_locked_pins_the_rank_but_keeps_the_beam_it_did_not_choose() -> None:
    """A pinned rank bounds the decision, not the beams carried beside it.

    The committed Tx BF is still zero past the scheduled rank, but that bound
    lives on ``tx_precoder`` — see
    ``test_bf_ue_holds_reported_tx_bf_at_the_scheduled_rank`` — which leaves the
    scheduler view free to keep the layer the lock declined. Keeping it is what
    would let a later phase pair a second layer onto a UE whose HARQ episode
    pinned rank 1; trimming it here would make that unreachable for the whole
    episode.
    """
    p = _p("locked")
    ul = init_link_state(p, "ul")
    _put_in_harq(ul, ue=0, i_prbg=0, rank=1)
    report = _regen(p, ul, _channel(p, seed=6, scale=100.0))
    view = SchedulerReport.from_report(report, direction="ul")

    assert int(report.reported_rank[0, 0]) == 1
    assert torch.count_nonzero(view.reported_precoder[0, :, 0, :, 0]) > 0
    # Per layer, since a retained beam may have a zero port component.
    assert float(view.reported_precoder[0, :, 1, :, 0].norm()) > 0.0


# --------------------------------------------------------------------------- #
# Free rank selection
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# config surface
# --------------------------------------------------------------------------- #


def test_retx_csi_rank_rejects_unknown_values() -> None:
    with pytest.raises(ValueError, match="retx_csi_rank"):
        Harq(retx_csi_rank="lock")

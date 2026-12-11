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


from __future__ import annotations

import math

import pytest
import torch

from _sim_params import sim_params
from aerial_sls.feedback.process import CsiFeedbackReport, SchedulerReport
from aerial_sls.feedback.srs import _score_rank, generate_user_feedback_ul
from aerial_sls.link_adaptation import ILLA
from aerial_sls.phy.parameters import default_phy_params
from aerial_sls.receiver.mmse import mmse_irc
from aerial_sls.sim_params import SimParams

COMPLEX = torch.complex64
REAL = torch.float32


def _setup() -> SimParams:
    return sim_params(num_tiers=0, num_ues_cell=3)


def test_generate_ul_feedback_runs() -> None:
    p = _setup()
    num_sc = p.num_prbgs * p.sched_alloc_size * 12
    H = (torch.randn(p.num_tx, p.num_rx, num_sc) + 1j * torch.randn(p.num_tx, p.num_rx, num_sc)).to(
        torch.complex64
    )
    r_cov = torch.ones(p.num_prbgs) * p.noise_floor_sc_ul
    report = generate_user_feedback_ul(p, 80.0, H, r_cov, serving_cell=0, slot=21)
    assert isinstance(report, CsiFeedbackReport)
    assert report.source == "srs"
    assert report.measured_direction == "ul"
    assert report.updated_slot == 21
    assert report.channel_estimate is not None
    assert report.channel_estimate.shape == (
        p.num_prbgs,
        p.sched_alloc_size,
        p.num_tx,
        p.num_rx,
    )


def test_rank_within_bounds() -> None:
    p = _setup()
    num_sc = p.num_prbgs * p.sched_alloc_size * 12
    H = (torch.randn(p.num_tx, p.num_rx, num_sc) + 1j * torch.randn(p.num_tx, p.num_rx, num_sc)).to(
        torch.complex64
    )
    r_cov = torch.ones(p.num_prbgs) * p.noise_floor_sc_ul
    report = generate_user_feedback_ul(p, range_loss=80.0, H_fd=H, r_cov=r_cov, serving_cell=0)
    for ialloc in range(p.num_prbgs):
        rnk = int(report.reported_rank[ialloc].item())
        assert 1 <= rnk <= p.max_ue_rank


# --------------------------------------------------------------------------- #
# Regression checks for the rank-scoring loop.
# These run offline so the formulas stay covered without an external oracle.
# --------------------------------------------------------------------------- #
def _paged(
    seed: int, num_bs_rx: int = 4, num_ue_tx: int = 2, sched_sz: int = 4
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    h = torch.complex(
        torch.randn(sched_sz, num_bs_rx, num_ue_tx, generator=g, dtype=REAL),
        torch.randn(sched_sz, num_bs_rx, num_ue_tx, generator=g, dtype=REAL),
    ).to(COMPLEX)
    _, _, vh = torch.linalg.svd(h, full_matrices=False)
    eye = torch.eye(num_bs_rx, dtype=REAL).unsqueeze(0).expand(sched_sz, -1, -1)
    return h, vh.mH, (1e-3 * eye).to(COMPLEX)


# The offline suite runs the float32 profile, so these compare at float32 rtol —
# still four orders of magnitude tighter than the 3 dB / sqrt(2) effects under test.
_RTOL32 = 1e-6


def test_power_split_costs_exactly_3db_at_rank2() -> None:
    """``V_sel = (1/sqrt(rnk)) * V`` (line 62) is worth exactly 3.0103 dB at rank 2."""
    h, v, r = _paged(seed=7)
    _, sinr_scored = _score_rank(h, v, 2, r, default_phy_params(), 0.1)
    sinr_unscaled = mmse_irc(torch.bmm(h, v[:, :, :2]), r)
    drop_db = 10.0 * torch.log10(sinr_unscaled / sinr_scored)
    assert torch.allclose(
        drop_db, torch.full_like(drop_db, 10.0 * math.log10(2.0)), rtol=_RTOL32, atol=0.0
    )


def test_power_split_is_absent_from_rank1() -> None:
    """Rank 1 divides by sqrt(1), so scoring must equal the unscaled SINR exactly."""
    h, v, r = _paged(seed=11)
    _, sinr_scored = _score_rank(h, v, 1, r, default_phy_params(), 0.1)
    assert torch.allclose(
        sinr_scored, mmse_irc(torch.bmm(h, v[:, :, :1]), r), rtol=_RTOL32, atol=0.0
    )


def test_stored_tx_bf_is_not_power_scaled() -> None:
    """Lines 90-92 store the *unscaled* ``V_alloc``, so every column stays unit-norm.

    A port that reused the scored precoder for storage would give 1/sqrt(2) here.
    """
    p = _setup()
    num_sc = p.num_prbgs * p.sched_alloc_size * 12
    g = torch.Generator().manual_seed(3)
    H = torch.complex(
        torch.randn(p.num_tx, p.num_rx, num_sc, generator=g, dtype=REAL),
        torch.randn(p.num_tx, p.num_rx, num_sc, generator=g, dtype=REAL),
    ).to(COMPLEX)
    r_cov = torch.full((p.num_prbgs,), 1e-6, dtype=REAL)
    report = generate_user_feedback_ul(p, range_loss=80.0, H_fd=H, r_cov=r_cov, serving_cell=0)
    for ia in range(p.num_prbgs):
        rnk = int(report.reported_rank[ia])
        assert report.singular_vectors is not None
        norms = report.singular_vectors[:, :rnk, :, ia].norm(dim=0)
        assert torch.allclose(norms, torch.ones_like(norms), rtol=_RTOL32, atol=0.0)


def test_eesm_sees_the_array_not_its_mean() -> None:
    """EESM must score a selective profile below its arithmetic mean."""
    phy = default_phy_params()
    # 8 PRBs x 2 layers spanning 30 dB — strongly selective.
    sinr = torch.logspace(-1.0, 2.0, 16, dtype=REAL).reshape(8, 2)
    mcs_arr, tbs_arr = ILLA.pooled_sinr_to_mcs_to_tbs(sinr, 2, phy, target_bler=0.1)

    collapsed = 10.0 ** (0.1 * (10.0 * sinr.log10()).mean())
    mcs_mean, tbs_mean = ILLA.pooled_sinr_to_mcs_to_tbs(
        collapsed.expand(1, 2), 2, phy, target_bler=0.1
    )
    assert mcs_arr < mcs_mean, f"array EESM {mcs_arr} should be pessimistic vs {mcs_mean}"
    assert tbs_arr < tbs_mean


def test_pooled_helper_matches_flat_and_shaped_input() -> None:
    """``num_vals = numel(sinr)``: pooling is over all samples, not per column."""
    phy = default_phy_params()
    sinr = torch.logspace(-1.0, 1.0, 12, dtype=REAL)
    a = ILLA.pooled_sinr_to_mcs_to_tbs(sinr.reshape(6, 2), 2, phy, target_bler=0.1)
    b = ILLA.pooled_sinr_to_mcs_to_tbs(sinr.reshape(2, 6), 2, phy, target_bler=0.1)
    assert a == b


def test_pooled_helper_returns_zero_when_no_mcs_meets_target() -> None:
    """An unschedulable rank scores zero instead of falling back to the lowest MCS."""
    phy = default_phy_params()
    mcs, tbs = ILLA.pooled_sinr_to_mcs_to_tbs(
        torch.full((4, 1), 1e-9, dtype=REAL), 1, phy, target_bler=0.1
    )
    assert (mcs, tbs) == (-1, 0.0)


def test_feedback_does_not_read_the_sinr_gap() -> None:
    """UL feedback omits the SINR gap applied by DL feedback and UL scheduling.

    Deleting the field makes any unexpected read an ``AttributeError``.
    """
    p = _setup()
    num_sc = p.num_prbgs * p.sched_alloc_size * 12
    H = torch.zeros(p.num_tx, p.num_rx, num_sc, dtype=COMPLEX)
    H[0, 0, :] = torch.tensor(1.0 + 0.5j, dtype=H.dtype, device=H.device)
    r_cov = torch.full((p.num_prbgs,), 1e-6, dtype=REAL)
    object.__setattr__(p, "sinr_gap_cqi_db", None)  # a read would now raise in the math
    with pytest.raises(TypeError):
        _ = 10.0 ** (0.1 * p.sinr_gap_cqi_db)
    generate_user_feedback_ul(p, range_loss=80.0, H_fd=H, r_cov=r_cov, serving_cell=0)


def _channel(p: SimParams, seed: int = 17) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    num_sc = p.num_prbgs * p.sched_alloc_size * 12
    shape = (p.num_tx, p.num_rx, num_sc)
    return torch.complex(
        torch.randn(shape, generator=generator, dtype=REAL),
        torch.randn(shape, generator=generator, dtype=REAL),
    ).to(COMPLEX)


def test_srs_reports_the_sinr_of_the_rank_it_selected() -> None:
    """``_score_rank`` already computes this; the report used to discard it."""
    p = _setup()
    r_cov = torch.full((p.num_prbgs,), 1e-4, dtype=REAL)
    report = generate_user_feedback_ul(p, 80.0, _channel(p), r_cov, serving_cell=0)

    assert report.reported_sinr is not None
    assert report.reported_sinr.shape == (
        p.max_ue_rank,
        p.sched_alloc_size,
        p.num_prbgs,
    )
    assert report.reported_sinr.dtype == REAL
    for allocation in range(p.num_prbgs):
        rank = int(report.reported_rank[allocation])
        column = report.reported_sinr[:, :, allocation]
        assert (column[:rank] > 0).all()
        assert (column[rank:] == 0).all()  # layers the UE did not select


def test_srs_sinr_is_the_post_power_split_value() -> None:
    """The stored SINR must match a rescore of the reported rank, not of rank 1."""
    p = _setup()
    r_cov = torch.full((p.num_prbgs,), 1e-4, dtype=REAL)
    h_fd = _channel(p)
    report = generate_user_feedback_ul(p, 80.0, h_fd, r_cov, serving_cell=0)

    scale = 10.0 ** (0.05 * 80.0)
    sched_sz = p.sched_alloc_size
    pages = (scale * h_fd[:, :, : sched_sz * 12]).reshape(p.num_tx, p.num_rx, sched_sz, 12)
    h_paged = pages.mean(dim=-1).permute(2, 0, 1)
    _, _, vh = torch.linalg.svd(h_paged, full_matrices=False)
    eye = torch.eye(p.num_tx, dtype=REAL).unsqueeze(0).expand(sched_sz, -1, -1)
    rank = int(report.reported_rank[0])
    assert p.phy is not None
    _, expected = _score_rank(
        h_paged, vh.mH, rank, (1e-4 * eye).to(COMPLEX), p.phy, p.target_bler_pdsch
    )

    assert report.reported_sinr is not None
    torch.testing.assert_close(report.reported_sinr[:rank, :, 0], expected.mT.to(REAL))


def test_singular_values_describe_the_channel_not_the_rank_decision() -> None:
    """Descending, and populated past ``reported_rank`` so WP2b can take a ratio."""
    p = _setup()
    r_cov = torch.full((p.num_prbgs,), 1e-4, dtype=REAL)
    report = generate_user_feedback_ul(p, 80.0, _channel(p), r_cov, serving_cell=0)

    values = report.singular_values
    assert values is not None
    assert values.shape == (p.max_ue_rank, p.sched_alloc_size, p.num_prbgs)
    assert (values > 0).all(), "every layer has a non-zero value, whatever the rank"
    assert (values.diff(dim=0) <= 0).all(), "descending"
    rank_one = report.reported_rank == 1
    if bool(rank_one.any()):
        held_back = values[1:, :, rank_one]
        assert (held_back > 0).all(), "a rank-1 UE still reports its second value"


def test_the_factors_reconstruct_the_sounded_channel() -> None:
    """The point of keeping them: the channel is recoverable without storing it.

    ``singular_channel`` is ``H @ V`` and ``singular_vectors`` is ``V``, so
    ``(H @ V) V^H`` returns ``H`` projected onto its top ``max_ue_rank``
    directions — everything a scheduler capped at that rank can act on.
    """
    p = _setup()
    r_cov = torch.full((p.num_prbgs,), 1e-4, dtype=REAL)
    channel = _channel(p)
    report = generate_user_feedback_ul(p, 80.0, channel, r_cov, serving_cell=0)

    assert report.singular_vectors is not None
    assert report.singular_channel is not None
    # (port, layer, prb, allocation) -> (allocation, prb, port, layer)
    vectors = report.singular_vectors.permute(3, 2, 0, 1)
    beams = report.singular_channel.permute(3, 2, 0, 1)
    reconstructed = beams @ vectors.mH

    stored = report.channel_estimate
    assert stored is not None
    # Project the stored channel onto the same subspace to compare like with like.
    expected = stored @ vectors @ vectors.mH
    torch.testing.assert_close(reconstructed, expected, rtol=1e-10, atol=1e-12)


def test_the_factors_are_not_masked_by_the_rank_decision() -> None:
    """A rank-1 UE still carries its second beam, as with the singular values.

    Without this a later phase could not pair a second layer onto a UE whose
    sounding happened to choose rank 1.
    """
    p = _setup()
    r_cov = torch.full((p.num_prbgs,), 1e-4, dtype=REAL)
    # Capped at rank 1, so every allocation reports less than it retains.
    report = generate_user_feedback_ul(p, 80.0, _channel(p), r_cov, serving_cell=0, max_rank=1)
    assert (report.reported_rank == 1).all()

    vectors, beams = report.singular_vectors, report.singular_channel
    assert vectors is not None and beams is not None
    # The sounding stores no masked pair beside them, and the view does not make
    # one: the rank decision is carried by `reported_rank` alone.
    assert report.reported_precoder is None
    assert report.effective_channel is None

    view = SchedulerReport.from_report(report, direction="ul")
    assert torch.equal(view.reported_precoder, vectors)
    assert view.effective_channel is not None
    assert torch.equal(view.effective_channel, beams)

    # Per layer, not per coefficient: the claim is that the layer is described,
    # and a beam may legitimately have a zero port component.
    assert (vectors[:, 1:].norm(dim=0) > 0).all()
    assert (beams[:, 1:].norm(dim=0) > 0).all()


def test_a_persisted_report_still_converts_to_a_downlink_view() -> None:
    """The call WP1c hit a NotImplementedError on, now served from the factors.

    Checks the reciprocity identity rather than just the absence of an
    exception: for ``H = U S V^H`` the reciprocal channel is ``H^T``, so the
    downlink precoder should be ``conj(U)`` and applying ``H^T`` to it should
    reproduce the effective channel the view reports.
    """
    p = _setup()
    r_cov = torch.full((p.num_prbgs,), 1e-4, dtype=REAL)
    channel = _channel(p)
    fresh = generate_user_feedback_ul(p, 80.0, channel, r_cov, serving_cell=0)
    stored = fresh.persisted()
    assert stored.channel_estimate is None, "the estimate is gone, as in a real run"

    view = SchedulerReport.from_report(stored, direction="dl")

    assert view.direction == "dl"
    assert view.reported_sinr is None
    assert view.effective_channel is not None
    # (port, layer, prb, allocation) -> (allocation, prb, port, layer)
    precoder = view.reported_precoder.permute(3, 2, 0, 1)
    effective = view.effective_channel.permute(3, 2, 0, 1)
    assert precoder.shape[-2] == p.num_tx, "the precoder spans the BS ports"
    assert effective.shape[-2] == p.num_rx, "the effective channel spans the UE ports"

    assert fresh.channel_estimate is not None
    reciprocal = fresh.channel_estimate.transpose(-2, -1)
    # Norm-relative, not element-relative: the product spans four orders of
    # magnitude, so a per-element tolerance is set by its smallest entries and
    # drifts with the band geometry. Measured 4.4e-7 at complex64 across seeds,
    # against 1.0 for a mis-conjugated precoder, so this holds the identity
    # roughly 20x tighter than float32 noise while still failing loudly.
    error = (reciprocal @ precoder - effective).norm() / effective.norm()
    assert error < 1e-5, f"reciprocity identity broken: relative error {error:.2e}"


def test_a_rank_the_sounding_did_not_choose_is_still_usable_downlink() -> None:
    """A rank-2 beam survives a rank-1 sounding, so another source may pick it.

    This is the point of carrying factors rather than a directional view: the
    reciprocal view is not masked to the rank SRS reported, so a policy taking
    its rank from CSI-RS and its beams from SRS can ask for two layers from a
    sounding that scored one. Checks that the extra layer is *usable* and not
    merely non-zero — unit-norm columns satisfying the same reciprocity
    identity — because a retained-but-degenerate beam would pass a
    non-zero check and then null the second stream.
    """
    p = _setup()
    assert p.max_ue_rank > 1, "the sounding has to be able to retain a rank it did not pick"
    r_cov = torch.full((p.num_prbgs,), 1e-4, dtype=REAL)
    channel = _channel(p)
    fresh = generate_user_feedback_ul(p, 80.0, channel, r_cov, serving_cell=0, max_rank=1)
    stored = fresh.persisted()
    assert (stored.reported_rank == 1).all(), "the sounding scored rank 1"

    view = SchedulerReport.from_report(stored, direction="dl")

    # (port, layer, prb, allocation) -> (allocation, prb, port, layer)
    precoder = view.reported_precoder.permute(3, 2, 0, 1)
    assert view.effective_channel is not None
    effective = view.effective_channel.permute(3, 2, 0, 1)
    assert fresh.channel_estimate is not None
    reciprocal = fresh.channel_estimate.transpose(-2, -1)

    # Slicing to 2 rather than to `reported_rank` is the combining policy in
    # miniature: the rank comes from elsewhere, the beams from this report.
    borrowed_rank = 2
    columns = precoder[..., :borrowed_rank].norm(dim=-2)
    torch.testing.assert_close(columns, torch.ones_like(columns), rtol=1e-4, atol=1e-5)

    error = (
        reciprocal @ precoder[..., :borrowed_rank] - effective[..., :borrowed_rank]
    ).norm() / effective[..., :borrowed_rank].norm()
    assert error < 1e-5, f"the borrowed layer breaks reciprocity: relative error {error:.2e}"

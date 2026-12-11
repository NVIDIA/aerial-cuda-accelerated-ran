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

"""Offline tests for per-PRBG CSI-RS feedback (``feedback/csirs.py``).

Offline structural and numerical checks for both DL-BF modes:
* **CSI-RS** (``== 2``) — codebook beam selection.
* **SRS** (``== 1``) — the wideband SVD precoder branch: dispatch,
  shapes/dtype, every-rank writes, the checks on a subcarrier-constant channel
  with a mean-``H^H H`` eigenvector reference and a propagation-delay ramp.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest
import torch

from aerial_sls.feedback.codebook import (
    build_codebooks,
    flatten_for_search,
)
from aerial_sls.feedback.csirs import (
    _pool_wideband_cqi,
    generate_user_feedback_prbg,
    warmup_feedback,
)
from aerial_sls.feedback.process import CsiFeedbackReport, CsiSource, FeedbackProcess
from aerial_sls.receiver.mmse import mmse_irc
from aerial_sls.runtime import RuntimeContext
from aerial_sls.scheduler.cqi import per_layer_sinr, rank_adjusted_sinr
from aerial_sls.sim_params import SimParams

COMPLEX = torch.complex64
REAL = torch.float32

N1 = N2 = 2
O1 = O2 = 4
NUM_TX = 2 * N1 * N2  # 8
NUM_RX = 2
NUM_CELLS = 2
N_ALLOC = 2
SCHED = 1  # RBs per allocation -> 12 subcarriers each
SIZE_FFT = N_ALLOC * SCHED * 12  # 24
MAX_RANK = 2
NOISE = 0.5
RANGE_LOSS = [-3.0, -5.0]
RCOV_FB = [0.5, 0.7]


def _process(
    source: CsiSource,
    max_rank: int = MAX_RANK,
    cqi_granularity: str = "per_allocation",
) -> FeedbackProcess:
    return FeedbackProcess(source, max_rank, 1, 0, ("D",), cqi_granularity)


def _deterministic_h() -> torch.Tensor:
    """Deterministic channel shaped ``(numCells, sizeFFT, numRx, numTx)``."""
    r = torch.arange(NUM_RX).view(1, 1, NUM_RX, 1)
    t = torch.arange(NUM_TX).view(1, 1, 1, NUM_TX)
    f = torch.arange(SIZE_FFT).view(1, SIZE_FFT, 1, 1)
    c = torch.arange(NUM_CELLS).view(NUM_CELLS, 1, 1, 1)
    idx = ((r + 1) + NUM_RX * t + NUM_RX * NUM_TX * f + NUM_RX * NUM_TX * SIZE_FFT * c).to(REAL)
    return torch.complex(torch.cos(0.1 * idx), torch.sin(0.07 * idx))


def _tiny_params() -> SimParams:
    inp = SimpleNamespace(
        srs_or_csirs_based_dl_bf=2,
        sinr_gap_cqi_db=0.5,
        scheduler_allocation_size_rbs=SCHED,
        max_ue_rank=MAX_RANK,
    )
    return cast(
        SimParams,
        SimpleNamespace(
            runtime=RuntimeContext(device="cpu"),
            inp=inp,
            # flat user-input fields (mirror of SimParams flattening).
            **vars(inp),
            num_cells=NUM_CELLS,
            num_rx=NUM_RX,
            size_fft=SIZE_FFT,
            num_prbgs=N_ALLOC,
            codebooks=build_codebooks(n1=N1, n2=N2, o1=O1, o2=O2),
            subcarrier_inds=torch.arange(SIZE_FFT),
            noise_floor_sc=NOISE,
        ),
    )


def _const_h() -> torch.Tensor:
    """Channel constant across subcarriers (SRS V_sel becomes a clean SVD vector)."""
    h = _deterministic_h()
    return h[:, 0:1, :, :].expand(NUM_CELLS, SIZE_FFT, NUM_RX, NUM_TX).contiguous()


# --------------------------------------------------------------------------- #
# 2. SRS-based DL BF (pagesvd precoder) — SRS feedback
# --------------------------------------------------------------------------- #
def test_srs_dispatch_writes_all_ranks_and_keeps_csi_rank() -> None:
    """SRS reports beamformers and SINR for every rank and allocation."""
    p, h = _tiny_params(), _deterministic_h()
    p.srs_or_csirs_based_dl_bf = 1
    report = generate_user_feedback_prbg(
        0, p, torch.tensor(RANGE_LOSS), h, torch.tensor(RCOV_FB), 0, slot=12
    )
    assert isinstance(report, CsiFeedbackReport)
    assert report.source == "srs"
    assert report.measured_direction == "dl"
    assert report.updated_slot == 12
    assert report.effective_channel is None
    assert torch.equal(report.reported_rank, torch.full((N_ALLOC,), 2.0, dtype=REAL))
    assert report.channel_estimate is not None
    assert report.channel_estimate.shape == (N_ALLOC, SCHED * 12, NUM_RX, NUM_TX)
    assert report.reported_precoder is not None
    assert report.reported_precoder.dtype == COMPLEX
    assert report.reported_sinr is not None
    assert report.reported_sinr.dtype == REAL
    for rnk in (1, 2):
        for ialloc in range(N_ALLOC):
            bf = report.reported_precoder[:, 0:rnk, ialloc, rnk - 1]
            assert bf.shape == (NUM_TX, rnk)
            assert bf.abs().sum() > 0.0
            assert (report.reported_sinr[0:rnk, ialloc, rnk - 1] > 0).all()


def test_srs_matches_a_mean_gram_eigenvector_reference() -> None:
    """Each allocation reports the leading eigenvectors of its mean ``H^H H``."""
    p, h = _tiny_params(), _deterministic_h()
    p.srs_or_csirs_based_dl_bf = 1
    report = generate_user_feedback_prbg(
        0, p, torch.tensor(RANGE_LOSS), h, torch.tensor(RCOV_FB), 0
    )

    gap = 10.0 ** (0.1 * 0.5)
    eye = torch.eye(NUM_RX, dtype=COMPLEX)
    serv_ch = h[0]
    scale = 10.0 ** (0.05 * RANGE_LOSS[0])
    nsub = SCHED * 12
    for ialloc in range(N_ALLOC):
        cir = scale * serv_ch[ialloc * nsub : (ialloc + 1) * nsub]
        v = torch.linalg.eigh((cir.mH @ cir).mean(dim=0)).eigenvectors.flip(-1)
        for rnk in (1, 2):
            v_sel = v[:, :rnk]
            sinr = (mmse_irc(cir @ v_sel, RCOV_FB[ialloc] * eye) / gap).mean(dim=0)
            assert report.reported_precoder is not None
            precoder = report.reported_precoder[:, 0:rnk, ialloc, rnk - 1]
            # Eigenvectors are unique only up to one phase per column.
            torch.testing.assert_close(
                (v_sel.mH @ precoder).abs(), torch.eye(rnk, dtype=REAL), rtol=0, atol=1e-5
            )
            assert report.reported_sinr is not None
            torch.testing.assert_close(report.reported_sinr[0:rnk, ialloc, rnk - 1], sinr)


def test_perfect_precoder_keeps_its_gain_under_a_propagation_delay_ramp() -> None:
    """A delay ramp rotates every per-sample SVD phase, but not the wideband precoder."""
    flat = _const_h()
    cycles_per_allocation = 1.5
    phase = cycles_per_allocation * torch.arange(SIZE_FFT, dtype=torch.float64) / (SCHED * 12)
    ramp = torch.polar(torch.ones_like(phase), -2 * torch.pi * phase).to(COMPLEX)
    report = generate_user_feedback_prbg(
        0,
        _tiny_params(),
        torch.tensor(RANGE_LOSS),
        flat * ramp.view(1, -1, 1, 1),
        torch.tensor(RCOV_FB),
        0,
        process=_process("perfect"),
    )

    scale = 10.0 ** (0.05 * RANGE_LOSS[0])
    _, values, vh = torch.linalg.svd(scale * flat[0, 0], full_matrices=False)
    gap = 10.0 ** (0.1 * 0.5)
    for ialloc in range(N_ALLOC):
        for rank in (1, 2):
            assert report.reported_precoder is not None
            precoder = report.reported_precoder[:, :rank, ialloc, rank - 1]
            identity = torch.eye(rank, dtype=COMPLEX)
            torch.testing.assert_close(precoder.mH @ precoder, identity, rtol=0, atol=1e-6)
            torch.testing.assert_close(
                (vh[:rank] @ precoder).abs(), identity.real, rtol=0, atol=1e-6
            )
            assert report.reported_sinr is not None
            torch.testing.assert_close(
                report.reported_sinr[:rank, ialloc, rank - 1],
                values[:rank].square() / (RCOV_FB[ialloc] * gap),
                rtol=1e-5,
                atol=0,
            )


@pytest.mark.parametrize("scale", [1e-7, 1e-23, 1e20])
def test_wideband_precoder_is_invariant_to_channel_scale(scale: float) -> None:
    """DL feedback preserves beam directions across channel amplitude scales."""
    channel = _deterministic_h()
    report = generate_user_feedback_prbg(
        0,
        _tiny_params(),
        torch.tensor(RANGE_LOSS),
        channel * scale,
        torch.tensor(RCOV_FB),
        0,
        process=_process("perfect"),
    )
    for allocation in range(N_ALLOC):
        sub = slice(allocation * SCHED * 12, (allocation + 1) * SCHED * 12)
        samples = channel[0, sub].reshape(-1, NUM_TX).to(torch.complex128)
        reference = torch.linalg.svd(samples, full_matrices=False).Vh.mH.to(COMPLEX)
        for rank in (1, 2):
            assert report.reported_precoder is not None
            vectors = report.reported_precoder[:, :rank, allocation, rank - 1]
            torch.testing.assert_close(vectors.mH @ vectors, torch.eye(rank, dtype=COMPLEX))
            torch.testing.assert_close(
                (reference[:, :rank].mH @ vectors).abs(), torch.eye(rank), rtol=0, atol=2e-5
            )


def test_srs_constant_channel_precoder_is_unit_orthonormal() -> None:
    """On a subcarrier-constant channel V_sel is the (clean) leading right
    singular subspace: unit-norm rank-1 column, orthonormal rank-2 columns."""
    p = _tiny_params()
    p.srs_or_csirs_based_dl_bf = 1
    report = generate_user_feedback_prbg(
        0, p, torch.tensor(RANGE_LOSS), _const_h(), torch.tensor(RCOV_FB), 0
    )
    for ialloc in range(N_ALLOC):
        assert report.reported_precoder is not None
        v1 = report.reported_precoder[:, 0, ialloc, 0]
        # atol reflects float32: the SVD-derived columns are orthonormal only to
        # float32 round-off (~6e-8 off-diagonal); the f64 path matched to 1e-9.
        assert torch.allclose(v1.norm(), torch.ones((), dtype=REAL), atol=1e-6)
        v2 = report.reported_precoder[:, 0:2, ialloc, 1]
        gram = v2.conj().transpose(-2, -1) @ v2
        assert torch.allclose(gram, torch.eye(2, dtype=COMPLEX), atol=1e-6)


# --------------------------------------------------------------------------- #
# 3. CSI-RS-based DL BF (Type-I codebook)
# --------------------------------------------------------------------------- #
def test_regular_rank1_selects_codebook_beam() -> None:
    """Rank-1 report stores a genuine (unit-norm) codebook column per allocation."""
    p, h = _tiny_params(), _deterministic_h()
    report = generate_user_feedback_prbg(
        0,
        p,
        torch.tensor(RANGE_LOSS),
        h,
        torch.tensor(RCOV_FB),
        0,
        slot=7,
        previous_rank=1,
    )
    assert isinstance(report, CsiFeedbackReport)
    assert report.source == "csirs"
    assert report.measured_direction == "dl"
    assert report.updated_slot == 7
    assert report.effective_channel is None
    assert int(report.reported_rank) == 1
    assert report.channel_estimate is not None
    assert report.channel_estimate.shape == (N_ALLOC, SCHED * 12, NUM_RX, NUM_TX)
    assert p.codebooks is not None
    wc1 = flatten_for_search(p.codebooks.rank1, 1)  # (numTx, ncols)
    for ialloc in range(N_ALLOC):
        assert report.reported_precoder is not None
        beam = report.reported_precoder[:, 0, ialloc, 0]
        assert torch.allclose(
            beam.abs().pow(2).sum().sqrt(), torch.ones((), dtype=REAL), atol=1e-12
        )
        # it equals one of the codebook columns
        match = (wc1 - beam[:, None]).abs().sum(0)
        assert float(match.min()) < 1e-12
        assert report.reported_sinr is not None
        assert float(report.reported_sinr[0, ialloc, 0]) > 0.0


def test_explicit_source_is_independent_of_configured_bf_mode() -> None:
    p, h = _tiny_params(), _deterministic_h()
    p.srs_or_csirs_based_dl_bf = 1

    report = generate_user_feedback_prbg(
        0,
        p,
        torch.tensor(RANGE_LOSS),
        h,
        torch.tensor(RCOV_FB),
        0,
        process=_process("csirs"),
        previous_rank=1,
    )

    assert report.source == "csirs"
    assert int(report.reported_rank) == 1


def test_the_downlink_sources_disagree_on_the_reported_rank_layout() -> None:
    """Pin the divergence `CsiFeedbackReport` documents, so the prose cannot rot.

    A consumer reading one source cannot tell these apart by axis position, and
    the two SVD branches differ from each other while reporting the same cap.
    """
    p, h = _tiny_params(), _deterministic_h()
    range_loss, r_cov = torch.tensor(RANGE_LOSS), torch.tensor(RCOV_FB)
    ranks = {}
    for source in ("csirs", "perfect", "srs"):
        report = generate_user_feedback_prbg(
            0, p, range_loss, h, r_cov, 0, process=_process(source), previous_rank=1
        )
        ranks[source] = report.reported_rank

    assert ranks["csirs"].shape == ()
    assert ranks["perfect"].shape == ()
    assert ranks["srs"].shape == (N_ALLOC,)
    assert float(ranks["perfect"]) == float(ranks["srs"][0]) == MAX_RANK


def test_only_the_codebook_leaves_candidate_ranks_without_sinr() -> None:
    """All downlink sources have a candidate-rank axis; some fill only one entry.

    For codebook feedback, a zero column represents an unreported rank, so
    consumers must read column ``reported_rank - 1``.
    """
    p, h = _tiny_params(), _deterministic_h()
    range_loss, r_cov = torch.tensor(RANGE_LOSS), torch.tensor(RCOV_FB)
    filled = {}
    for source in ("csirs", "perfect", "srs"):
        report = generate_user_feedback_prbg(
            0, p, range_loss, h, r_cov, 0, process=_process(source), previous_rank=1
        )
        assert report.reported_sinr is not None
        assert report.reported_sinr.shape == (MAX_RANK, N_ALLOC, MAX_RANK)
        filled[source] = [
            bool((report.reported_sinr[:, :, candidate_rank_index] > 0).any())
            for candidate_rank_index in range(MAX_RANK)
        ]

    assert filled["csirs"] == [True, False], "the codebook searched rank 1 alone"
    assert filled["perfect"] == filled["srs"] == [True, True]


def test_unknown_explicit_source_is_rejected_before_writes() -> None:
    p, h = _tiny_params(), _deterministic_h()

    with pytest.raises(ValueError, match="unsupported CSI source"):
        generate_user_feedback_prbg(
            0,
            p,
            torch.tensor(RANGE_LOSS),
            h,
            torch.tensor(RCOV_FB),
            0,
            process=_process(cast(CsiSource, "bogus")),
        )


def test_report_does_not_alias_the_input_channel() -> None:
    p, h = _tiny_params(), _deterministic_h()
    report = generate_user_feedback_prbg(
        0, p, torch.tensor(RANGE_LOSS), h, torch.tensor(RCOV_FB), 0, previous_rank=1
    )

    h.zero_()

    assert report.reported_precoder is not None
    assert torch.count_nonzero(report.reported_precoder) > 0
    assert report.reported_sinr is not None
    assert torch.count_nonzero(report.reported_sinr) > 0


# --------------------------------------------------------------------------- #
# 4. Wideband CQI collapse — the one value a UE reports
# --------------------------------------------------------------------------- #
def test_pooling_averages_across_frequency_before_pooling_across_layers() -> None:
    """The two orders are different numbers, so the rule needs pinning, not prose.

    Values chosen so the orders separate widely: each layer is strong in one
    allocation and weak in the other, which the arithmetic mean smooths before the
    geometric mean sees it, and which the opposite order cannot recover from.
    """
    sinr = torch.tensor([[100.0, 1.0], [1.0, 100.0]], dtype=REAL)  # (allocation, layer)

    pooled = _pool_wideband_cqi(sinr)

    per_layer_first = sinr.mean(dim=0).prod().sqrt()  # 50.5
    per_allocation_first = sinr.prod(dim=1).sqrt().mean()  # 10.0
    assert torch.allclose(pooled, per_layer_first.expand_as(sinr))
    assert not torch.allclose(per_layer_first, per_allocation_first)


def test_pooling_a_single_layer_is_the_plain_average() -> None:
    """With one layer the geometric step is the identity, so the rule collapses."""
    sinr = torch.tensor([[4.0], [9.0], [2.0]], dtype=REAL)

    assert torch.allclose(_pool_wideband_cqi(sinr), torch.full((3, 1), 5.0, dtype=REAL))


@pytest.mark.parametrize("rank", [1, 2])
def test_a_wideband_report_flattens_frequency_and_layers_together(rank: int) -> None:
    """One CQI for a rank-2 codeword is one number, not one per layer."""
    p, h = _tiny_params(), _deterministic_h()
    args = (0, p, torch.tensor(RANGE_LOSS), h, torch.tensor(RCOV_FB), 0)
    measured = generate_user_feedback_prbg(
        *args, process=_process("csirs"), previous_rank=rank
    ).reported_sinr
    reported = generate_user_feedback_prbg(
        *args, process=_process("csirs", cqi_granularity="wideband"), previous_rank=rank
    ).reported_sinr

    assert reported is not None
    filled = reported[0:rank, :, rank - 1]
    assert measured is not None
    assert torch.allclose(filled, _pool_wideband_cqi(measured[0:rank, :, rank - 1].T).T)
    assert filled.unique().numel() == 1, "flat across both allocations and layers"
    # The layout retains its shape and zero entries for the unreported rank.
    assert reported.shape == measured.shape
    assert bool((reported[:, :, rank % MAX_RANK] == 0).all())


def test_the_measured_form_stays_bit_exact_when_nothing_asks_to_collapse() -> None:
    """`per_allocation` and an inferred process are the path greedy reads."""
    p, h = _tiny_params(), _deterministic_h()
    args = (0, p, torch.tensor(RANGE_LOSS), h, torch.tensor(RCOV_FB), 0)

    inferred = generate_user_feedback_prbg(*args, previous_rank=2)
    explicit = generate_user_feedback_prbg(
        *args, process=_process("csirs", cqi_granularity="per_allocation"), previous_rank=2
    )

    assert inferred.reported_sinr is not None
    assert explicit.reported_sinr is not None
    assert torch.equal(inferred.reported_sinr, explicit.reported_sinr)
    assert inferred.reported_sinr[0, 0, 1] != inferred.reported_sinr[0, 1, 1]


def test_warmup_reports_the_collapsed_value_too() -> None:
    """The rank decision reads per-allocation SINR; only the report collapses."""
    p, h = _tiny_params(), _deterministic_h()
    args = (p, torch.tensor(RANGE_LOSS), h, 0)
    measured = warmup_feedback(*args, process=_process("csirs"))
    reported = warmup_feedback(*args, process=_process("csirs", cqi_granularity="wideband"))

    rank = int(measured.reported_rank)
    assert int(reported.reported_rank) == rank
    assert measured.reported_precoder is not None
    assert reported.reported_precoder is not None
    assert torch.equal(reported.reported_precoder, measured.reported_precoder)
    assert reported.reported_sinr is not None
    assert reported.reported_sinr[0:rank, :, rank - 1].unique().numel() == 1


def test_warmup_sets_rank_and_writes_all_allocs() -> None:
    p, h = _tiny_params(), _deterministic_h()
    report = warmup_feedback(p, torch.tensor(RANGE_LOSS), h, 0)
    rnk = int(report.reported_rank)
    assert rnk in (1, 2)
    for ialloc in range(N_ALLOC):
        assert report.reported_precoder is not None
        assert report.reported_precoder[:, 0:rnk, ialloc, rnk - 1].abs().sum() > 0.0
        assert report.reported_sinr is not None
        assert (report.reported_sinr[0:rnk, ialloc, rnk - 1] > 0).all()


# --------------------------------------------------------------------------- #
# 5. The scheduler's rank model against this measurement
# --------------------------------------------------------------------------- #
def _conditioned_h(ratio: float) -> torch.Tensor:
    """The fixture channel with the serving cell's ``sigma_2 / sigma_1`` set.

    Keeps the singular *vectors*, so the codebook grid sits the same way against
    the channel at every ratio and conditioning is the only thing that moves.
    """
    h = _const_h().clone()
    u, s, vh = torch.linalg.svd(h[0, 0], full_matrices=False)
    rebuilt = u @ torch.diag(torch.stack([s[0], s[0] * ratio]).to(u.dtype)) @ vh
    h[0] = rebuilt.unsqueeze(0).expand_as(h[0])
    return h


def _report_sinr(h: torch.Tensor, source: CsiSource, rank: int) -> torch.Tensor:
    """Return a source's ``(layer, allocation)`` SINR for one candidate rank."""
    report = generate_user_feedback_prbg(
        0,
        _tiny_params(),
        torch.tensor(RANGE_LOSS),
        h,
        torch.tensor(RCOV_FB),
        0,
        process=_process(source),
        previous_rank=rank,
    )
    assert report.reported_sinr is not None
    return report.reported_sinr[0:rank, :, rank - 1]


def _singular_values(h: torch.Tensor) -> torch.Tensor:
    """``(layer, allocation)`` singular values as the report scales the channel."""
    scale = 10.0 ** (0.05 * RANGE_LOSS[0])
    values = torch.linalg.svdvals(scale * h[0, 0])
    return values.reshape(MAX_RANK, 1).expand(MAX_RANK, N_ALLOC)


@pytest.mark.parametrize("ratio", [0.014, 0.1, 0.5, 1.0])
def test_the_rank_model_reproduces_the_measured_svd_report(ratio: float) -> None:
    """Normalize the legacy SVD report to the model's unit total-power budget."""
    h = _conditioned_h(ratio)
    one_layer, measured = _report_sinr(h, "perfect", 1), _report_sinr(h, "perfect", 2)

    predicted = rank_adjusted_sinr(one_layer, _singular_values(h), 1, 2)

    assert torch.allclose(predicted, (measured / 2).prod(dim=0).sqrt(), rtol=1e-5)
    assert torch.allclose(per_layer_sinr(one_layer, _singular_values(h), 1), measured, rtol=1e-4)


def test_a_codebook_rank_2_report_is_leakage_limited_not_singular_value_limited() -> None:
    """A nonaligned codebook fixture has losses beyond its total-power split."""
    h = _conditioned_h(1.0)
    singular_values = _singular_values(h)
    assert float(singular_values[0, 0]) == pytest.approx(float(singular_values[1, 0]))

    p = _tiny_params()
    report = generate_user_feedback_prbg(
        0,
        p,
        torch.tensor(RANGE_LOSS),
        h,
        torch.tensor(RCOV_FB),
        0,
        process=_process("csirs"),
        previous_rank=2,
    )
    assert report.reported_precoder is not None
    assert report.reported_sinr is not None
    codebook = report.reported_sinr[:2, 0, 1]
    aligned = _report_sinr(h, "perfect", 2)[:, 0]

    assert float(aligned[0] / aligned[1]) == pytest.approx(1.0, abs=0.01)
    # Codebook layer indices follow precoder column order.
    strongest = codebook.max()
    assert float(strongest / codebook.min()) > 10.0
    assert float(strongest) == pytest.approx(float(_report_sinr(h, "csirs", 1)[0, 0]) / 2, rel=0.01)

    # The channel is flat across subcarriers, so one sample suffices per allocation.
    channel = h[0, 0] * 10.0 ** (0.05 * RANGE_LOSS[0])
    gap = 10.0 ** (0.1 * p.sinr_gap_cqi_db)
    eye = torch.eye(NUM_RX, dtype=torch.complex128)
    for allocation in range(N_ALLOC):
        precoder = report.reported_precoder[:, :2, allocation, 1]
        effective_channel = (channel @ precoder).to(eye.dtype)
        noise_covariance = RCOV_FB[allocation] * eye
        for layer in range(2):
            desired = effective_channel[:, layer]
            interferer = effective_channel[:, 1 - layer]
            # The other stream contributes a rank-one term to the noise covariance.
            covariance = noise_covariance + torch.outer(interferer, interferer.conj())
            combiner = torch.linalg.solve(covariance, desired)
            expected = (torch.vdot(desired, combiner).real / gap).to(REAL)
            torch.testing.assert_close(report.reported_sinr[layer, allocation, 1], expected)


def test_rank_one_codebook_quality_is_close_to_svd_on_this_fixture() -> None:
    """This fixture's small beam mismatch is not an accuracy bound for the model."""
    h = _conditioned_h(1.0)

    codebook = float(_report_sinr(h, "csirs", 1)[0, 0])
    aligned = float(_report_sinr(h, "perfect", 1)[0, 0])

    assert codebook == pytest.approx(aligned, rel=0.05)

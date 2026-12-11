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

import pytest
import torch

from _sim_params import sim_params
from aerial_sls.feedback.srs import (
    _bytes_per_ue,
    _chunk_size,
    _normalize_channel_amplitude,
    _right_singular_vectors,
    generate_user_feedback_ul,
    generate_user_feedback_ul_batched,
)
from aerial_sls.runtime import RuntimeContext
from aerial_sls.sim_params import SimParams

COMPLEX = torch.complex64
REAL = torch.float32


def _inputs(
    num_ues: int = 3, seed: int = 11, runtime: RuntimeContext | None = None
) -> tuple[SimParams, torch.Tensor, torch.Tensor, torch.Tensor]:
    p = sim_params(num_tiers=0, num_ues_cell=num_ues, runtime=runtime)
    generator = torch.Generator(device=torch.empty(0).device).manual_seed(seed)
    total_sc = p.num_prbgs * p.sched_alloc_size * 12
    h_fd = torch.complex(
        torch.randn(num_ues, p.num_tx, p.num_rx, total_sc, generator=generator, dtype=REAL),
        torch.randn(num_ues, p.num_tx, p.num_rx, total_sc, generator=generator, dtype=REAL),
    ).to(COMPLEX)
    losses = torch.linspace(65.0, 85.0, num_ues, dtype=REAL)
    covariance = torch.full(
        (num_ues, p.num_prbgs),
        1e-4,
        dtype=REAL,
    )
    return p, h_fd, losses, covariance


def _projector(v: torch.Tensor, rank: int) -> torch.Tensor:
    return v[:, :rank].to(torch.complex128) @ v[:, :rank].to(torch.complex128).mH


def test_eigh_matches_svd_subspaces() -> None:
    generator = torch.Generator().manual_seed(3)
    h = torch.complex(
        torch.randn(12, 8, 4, generator=generator),
        torch.randn(12, 8, 4, generator=generator),
    ).to(COMPLEX)
    vectors = _right_singular_vectors(h)
    _, _, vh = torch.linalg.svd(h, full_matrices=False)
    for rank in (1, 2):
        assert torch.allclose(
            _projector(vectors, rank),
            _projector(vh.mH, rank),
            rtol=2e-4,
            atol=2e-5,
        )


@pytest.mark.parametrize("scale", [1e-7, 1e-23, 1e20])
def test_normalized_channel_preserves_svd_beams_across_amplitudes(scale: float) -> None:
    """Normalization keeps the Gram solve's leading beams at extreme amplitudes."""
    generator = torch.Generator().manual_seed(17)
    channel = torch.complex(
        torch.randn(4, 64, generator=generator),
        torch.randn(4, 64, generator=generator),
    )
    reference = torch.linalg.svd(channel, full_matrices=False).Vh.mH[:, :4]
    normalized = _normalize_channel_amplitude(channel * scale)
    vectors = _right_singular_vectors(normalized)[:, :4]
    torch.testing.assert_close(vectors.mH @ vectors, torch.eye(4, dtype=COMPLEX))
    torch.testing.assert_close((reference.mH @ vectors).abs(), torch.eye(4), rtol=0, atol=2e-5)


def test_normalized_zero_channel_stays_finite() -> None:
    """A zero channel is valid input to the beam solve."""
    channel = torch.zeros(2, 4, 64, dtype=COMPLEX)
    normalized = _normalize_channel_amplitude(channel)
    assert torch.isfinite(normalized).all()
    torch.testing.assert_close(normalized, channel)


def test_batched_feedback_matches_scalar_rank_and_subspace() -> None:
    p, h_fd, losses, covariance = _inputs()
    report = generate_user_feedback_ul_batched(p, losses, h_fd, covariance, slot=8)
    scalar_reports = [
        generate_user_feedback_ul(
            p,
            float(losses[ue]),
            h_fd[ue],
            covariance[ue],
            serving_cell=0,
        )
        for ue in range(h_fd.shape[0])
    ]

    assert report.source == "srs"
    assert report.updated_slot == 8
    assert torch.equal(report.reported_rank, torch.stack([r.reported_rank for r in scalar_reports]))
    for ue, scalar in enumerate(scalar_reports):
        for allocation in range(p.num_prbgs):
            rank = int(scalar.reported_rank[allocation])
            for sample in range(p.sched_alloc_size):
                assert report.singular_vectors is not None
                v_batch = report.singular_vectors[ue, :, :, sample, allocation]
                assert scalar.singular_vectors is not None
                v_scalar = scalar.singular_vectors[:, :, sample, allocation]
                assert torch.allclose(
                    _projector(v_batch, rank),
                    _projector(v_scalar, rank),
                    rtol=3e-4,
                    atol=3e-5,
                )
                assert report.singular_channel is not None
                h_batch = report.singular_channel[ue, :, :rank, sample, allocation]
                assert scalar.singular_channel is not None
                h_scalar = scalar.singular_channel[:, :rank, sample, allocation]
                covariance_batch = h_batch @ h_batch.mH
                covariance_scalar = h_scalar @ h_scalar.mH
                relative_error = torch.linalg.vector_norm(
                    covariance_batch - covariance_scalar
                ) / torch.linalg.vector_norm(covariance_scalar)
                assert float(relative_error) < 1e-4


def test_locked_rank_and_chunking_are_stable() -> None:
    p, h_fd, losses, covariance = _inputs(num_ues=4)
    locked = torch.zeros(4, p.num_prbgs, dtype=REAL)
    locked[0, ::2] = 1
    locked[1, 1::2] = 2
    full = generate_user_feedback_ul_batched(p, losses, h_fd, covariance, locked)
    one_ue_bytes = _chunk_size(p, 4, h_fd.dtype, 1 << 30)
    assert one_ue_bytes == 4
    chunked = generate_user_feedback_ul_batched(
        p,
        losses,
        h_fd,
        covariance,
        locked,
        workspace_bytes=_bytes_per_ue(p, h_fd.dtype),
    )

    assert torch.equal(full.reported_rank, chunked.reported_rank)
    assert full.singular_vectors is not None
    assert chunked.singular_vectors is not None
    assert torch.allclose(full.singular_vectors, chunked.singular_vectors)
    assert full.singular_channel is not None
    assert chunked.singular_channel is not None
    assert torch.allclose(full.singular_channel, chunked.singular_channel)
    assert torch.equal(full.reported_rank[0, ::2], torch.ones_like(locked[0, ::2]))
    assert torch.equal(full.reported_rank[1, 1::2], torch.full_like(locked[1, 1::2], 2))


def test_odd_sized_batch_matches_two_ue_chunks() -> None:
    p, h_fd, losses, covariance = _inputs(num_ues=5)
    full_report = generate_user_feedback_ul_batched(p, losses, h_fd, covariance)
    chunked_report = generate_user_feedback_ul_batched(
        p,
        losses,
        h_fd,
        covariance,
        workspace_bytes=2 * _bytes_per_ue(p, h_fd.dtype),
    )

    assert torch.equal(full_report.reported_rank, chunked_report.reported_rank)
    assert full_report.singular_vectors is not None
    assert chunked_report.singular_vectors is not None
    assert torch.allclose(full_report.singular_vectors, chunked_report.singular_vectors)
    assert full_report.singular_channel is not None
    assert chunked_report.singular_channel is not None
    assert torch.allclose(full_report.singular_channel, chunked_report.singular_channel)
    assert full_report.channel_estimate is not None
    assert chunked_report.channel_estimate is not None
    assert torch.allclose(full_report.channel_estimate, chunked_report.channel_estimate)


@pytest.mark.parametrize("field", ["h_fd", "range_loss", "covariance", "locked_rank"])
def test_batched_feedback_rejects_invalid_input_shapes(field: str) -> None:
    p, h_fd, losses, covariance = _inputs()
    values = {
        "h_fd": h_fd,
        "range_loss": losses,
        "covariance": covariance,
        "locked_rank": torch.ones_like(covariance),
    }
    values[field] = values[field][:-1]

    with pytest.raises(ValueError, match="shape"):
        generate_user_feedback_ul_batched(
            p,
            values["range_loss"],
            values["h_fd"],
            values["covariance"],
            values["locked_rank"],
        )


@pytest.mark.parametrize("value", [0.0, -1.0, float("inf"), float("nan")])
def test_batched_feedback_rejects_invalid_covariance(value: float) -> None:
    p, h_fd, losses, covariance = _inputs(num_ues=1)
    covariance[0, 0] = value

    with pytest.raises(ValueError, match="positive and finite"):
        generate_user_feedback_ul_batched(
            p,
            losses,
            h_fd,
            covariance,
        )


@pytest.mark.parametrize("rank", [-1.0, 3.0])
def test_batched_feedback_rejects_locked_rank_out_of_range(rank: float) -> None:
    p, h_fd, losses, covariance = _inputs(num_ues=1)
    locked = torch.full_like(covariance, rank)

    with pytest.raises(ValueError, match="locked_rank values"):
        generate_user_feedback_ul_batched(
            p,
            losses,
            h_fd,
            covariance,
            locked,
        )


def test_batched_feedback_rejects_real_channel() -> None:
    p, h_fd, losses, covariance = _inputs(num_ues=1)

    with pytest.raises(ValueError, match="must be complex"):
        generate_user_feedback_ul_batched(
            p,
            losses,
            h_fd.real,
            covariance,
        )


def test_workspace_accounts_for_channel_precision() -> None:
    p, _, _, _ = _inputs(num_ues=1)
    budget = 2 * _bytes_per_ue(p, torch.complex64)

    assert _chunk_size(p, 5, torch.complex128, budget) <= _chunk_size(p, 5, torch.complex64, budget)
    with pytest.raises(MemoryError, match="exceeding"):
        _chunk_size(p, 1, torch.complex64, 1)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_workspace_reserves_solver_peak_and_precision_scaled_live_buffers(
    dtype: torch.dtype,
) -> None:
    p, _, _, _ = _inputs(num_ues=1)
    allocations, prbs, receive, transmit, rank = (
        p.num_prbgs,
        p.sched_alloc_size,
        p.num_tx,
        p.num_rx,
        p.max_ue_rank,
    )
    complex_elements = (
        allocations
        * prbs
        * (3 * receive * transmit + 2 * transmit**2 + 3 * receive * rank + transmit * rank)
    )
    real_elements = 4 * allocations * rank + (2 + rank) * allocations * prbs * rank
    itemsize = 8 if dtype == torch.complex64 else 16
    expected = (134 << 20) + itemsize * complex_elements + (itemsize // 2) * real_elements

    estimate = _bytes_per_ue(p, dtype)

    assert estimate == expected
    assert estimate >= 141_482_496, "retain the archived A100 peak as the solver reserve floor"
    assert _chunk_size(p, 5, dtype, 2 * expected) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_parity_and_workspace_bound() -> None:
    with torch.device("cuda"):
        p, h_fd, losses, covariance = _inputs(
            num_ues=1, seed=31, runtime=RuntimeContext(device="cuda")
        )
        locked = torch.ones(1, p.num_prbgs, dtype=torch.float32)
        scalar = generate_user_feedback_ul(
            p,
            float(losses[0]),
            h_fd[0],
            covariance[0],
            serving_cell=0,
            locked_rank=locked[0],
        )
        batched = generate_user_feedback_ul_batched(
            p,
            losses,
            h_fd,
            covariance,
            locked,
        )
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        generate_user_feedback_ul_batched(
            p,
            losses,
            h_fd,
            covariance,
            locked,
        )
        torch.cuda.synchronize()
        transient = torch.cuda.max_memory_allocated() - baseline
    assert torch.equal(batched.reported_rank[0], scalar.reported_rank)
    assert transient <= _bytes_per_ue(p, h_fd.dtype)
    rank = int(scalar.reported_rank[0])
    for sample in range(p.sched_alloc_size):
        assert batched.singular_vectors is not None
        v_batch = batched.singular_vectors[0, :, :, sample, 0]
        assert scalar.singular_vectors is not None
        v_scalar = scalar.singular_vectors[:, :, sample, 0]
        assert torch.allclose(
            _projector(v_batch, rank),
            _projector(v_scalar, rank),
            rtol=3e-4,
            atol=3e-5,
        )
    assert batched.singular_channel is not None
    assert scalar.singular_channel is not None
    assert torch.allclose(
        batched.singular_channel[0].abs(),
        scalar.singular_channel.abs(),
        rtol=3e-4,
        atol=3e-5,
    )


def test_singular_values_agree_between_the_scalar_and_batched_paths() -> None:
    """The scalar path SVDs the channel; the batched one eigendecomposes its Gram.

    So the batched values are square roots of eigenvalues and carry the squared
    condition number. WP2b reads the ratio of the leading two, so a disagreement
    here — in magnitude or in ordering — is a silent wrong answer downstream.
    """
    p, h_fd, losses, covariance = _inputs()
    batched = generate_user_feedback_ul_batched(p, losses, h_fd, covariance)
    scalar = [
        generate_user_feedback_ul(p, float(losses[ue]), h_fd[ue], covariance[ue], serving_cell=0)
        for ue in range(h_fd.shape[0])
    ]

    for ue, one in enumerate(scalar):
        assert batched.singular_values is not None
        torch.testing.assert_close(
            batched.singular_values[ue], one.singular_values, rtol=1e-6, atol=1e-9
        )
    assert batched.singular_values is not None
    assert (batched.singular_values.diff(dim=1) <= 0).all(), "descending"


def test_batched_sinr_matches_the_scalar_path() -> None:
    p, h_fd, losses, covariance = _inputs()
    batched = generate_user_feedback_ul_batched(p, losses, h_fd, covariance)

    for ue in range(h_fd.shape[0]):
        one = generate_user_feedback_ul(
            p, float(losses[ue]), h_fd[ue], covariance[ue], serving_cell=0
        )
        for allocation in range(p.num_prbgs):
            rank = int(one.reported_rank[allocation])
            assert one.reported_sinr is not None
            assert batched.reported_sinr is not None
            torch.testing.assert_close(
                batched.reported_sinr[ue, :rank, :, allocation],
                one.reported_sinr[:rank, :, allocation],
                rtol=2e-4,
                atol=2e-5,
            )


def test_chunking_preserves_the_new_fields() -> None:
    """Both are built per chunk, so a chunk boundary must not shift them."""
    p, h_fd, losses, covariance = _inputs(num_ues=5)
    full = generate_user_feedback_ul_batched(p, losses, h_fd, covariance)
    chunked = generate_user_feedback_ul_batched(
        p,
        losses,
        h_fd,
        covariance,
        workspace_bytes=2 * _bytes_per_ue(p, h_fd.dtype),
    )

    assert full.singular_values is not None
    assert chunked.singular_values is not None
    assert torch.equal(full.singular_values, chunked.singular_values)
    assert full.reported_sinr is not None
    assert chunked.reported_sinr is not None
    assert torch.equal(full.reported_sinr, chunked.reported_sinr)


def _subspace_projector(field: torch.Tensor) -> torch.Tensor:
    """Orthonormal projector onto the span of one UE's stored factor.

    ``(port, layer, prb, allocation) -> (allocation, prb, port, port)``.
    Column norms differ between the two factors — ``singular_channel`` carries
    the channel gain — so normalize before projecting to compare both on one
    scale. Individual vectors are free up to sign and phase; the span is not.
    """
    matrix = field.permute(3, 2, 0, 1)
    basis = matrix / matrix.norm(dim=-2, keepdim=True).clamp_min(1e-30)
    return basis @ basis.mH


def test_the_unmasked_factors_match_across_paths() -> None:
    """Both generators must agree, as they already do for the masked fields.

    Loose by the standards of this file because the batched path reaches the
    vectors through the Gram matrix, which squares the condition number — the
    same tradeoff `test_singular_values_agree_between_the_scalar_and_batched_paths`
    documents, but visible here at roughly a hundred times single-precision eps
    rather than at the values' far smaller spread.
    """
    p, h_fd, losses, covariance = _inputs()
    batched = generate_user_feedback_ul_batched(p, losses, h_fd, covariance)

    for ue in range(h_fd.shape[0]):
        single = generate_user_feedback_ul(
            p, float(losses[ue]), h_fd[ue], covariance[ue], serving_cell=0
        )
        for field in ("singular_vectors", "singular_channel"):
            want, got = getattr(single, field), getattr(batched, field)
            assert want is not None and got is not None
            torch.testing.assert_close(
                _subspace_projector(want),
                _subspace_projector(got[ue]),
                rtol=1e-3,
                atol=1e-4,
            )


def test_a_source_rank_cap_limits_scoring_but_not_retained_factors() -> None:
    """A source-local ``max_rank`` caps the rank search, not what is described.

    The two caps are separable and the batched path once conflated them, which
    left a capped report reporting a second singular value while zeroing that
    layer's vector and channel — a layer described as present by one field and
    absent by two others. Both paths must retain out to the global
    ``max_ue_rank`` so a later consumer can still choose a rank this report
    did not.
    """
    p, h_fd, losses, covariance = _inputs()
    assert p.max_ue_rank > 1, "the cap has to be able to bite for this to test anything"
    batched = generate_user_feedback_ul_batched(p, losses, h_fd, covariance, max_rank=1)

    assert bool((batched.reported_rank == 1).all()), "scoring is capped"
    for field in ("singular_values", "singular_vectors", "singular_channel"):
        beyond = getattr(batched, field)[..., 1, :, :]
        assert beyond.abs().amax() > 0.0, f"{field} describes the layer scoring skipped"

    for ue in range(h_fd.shape[0]):
        single = generate_user_feedback_ul(
            p, float(losses[ue]), h_fd[ue], covariance[ue], serving_cell=0, max_rank=1
        )
        for field in ("singular_vectors", "singular_channel"):
            want, got = getattr(single, field), getattr(batched, field)
            torch.testing.assert_close(
                _subspace_projector(want),
                _subspace_projector(got[ue]),
                rtol=1e-3,
                atol=1e-4,
            )

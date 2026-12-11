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

"""Verify PRB-resolved channel scaling, rank evaluation, and link adaptation."""

from __future__ import annotations

from typing import TypedDict, Unpack

import pytest
import torch

from aerial_sls.api import Scheduler
from aerial_sls.link_adaptation.illa import ILLA
from aerial_sls.phy import default_phy_params
from aerial_sls.phy.parameters import PhyParams
from aerial_sls.scheduler.baseline.rank_evaluation import RankEstimates, evaluate_ranks
from aerial_sls.scheduler.precoding import post_rzf_sinr, rzf_precoder

COMPLEX = torch.complex64
REAL = torch.float32

_PORTS = 4
_LAYERS = 2
_PRBS = 16
_ALLOCS = 3
_REG = 1e-6
_TARGET = 0.1


def _beams(n_ue: int = 2, *, seed: int = 0) -> torch.Tensor:
    """``(UE, port, layer, PRB, allocation)`` orthonormal sounding beams."""
    generator = torch.Generator().manual_seed(seed)
    pages = torch.randn(n_ue, _PRBS, _ALLOCS, _PORTS, _LAYERS, dtype=COMPLEX, generator=generator)
    beams, _ = torch.linalg.qr(pages)
    return beams.permute(0, 3, 4, 1, 2).contiguous()


def _singular_values(*per_layer: float, n_ue: int = 2) -> torch.Tensor:
    """``(UE, layer, PRB, allocation)`` singular values, flat over frequency."""
    values = torch.tensor(per_layer, dtype=REAL).reshape(1, _LAYERS, 1, 1)
    return values.expand(n_ue, _LAYERS, _PRBS, _ALLOCS).contiguous()


class _RankOptions(TypedDict, total=False):
    beams: torch.Tensor
    singular_values: torch.Tensor
    wideband_cqi: torch.Tensor
    reported_rank: torch.Tensor
    olla_weight: torch.Tensor
    illa: ILLA
    phy: PhyParams
    max_rank: int
    regularization: float
    target_bler: float
    precoding_size_rbs: int


def _evaluate(**overrides: Unpack[_RankOptions]) -> RankEstimates:
    """Evaluate candidate ranks for a two-UE fixture, with optional overrides."""
    kwargs: _RankOptions = {
        "beams": _beams(),
        "singular_values": _singular_values(2.0, 1.0),
        "wideband_cqi": torch.tensor([10.0, 4.0], dtype=REAL),
        "reported_rank": torch.tensor([1, 1]),
        "olla_weight": torch.ones(2, dtype=REAL),
        "illa": ILLA(),
        "phy": default_phy_params(),
        "max_rank": _LAYERS,
        "regularization": _REG,
        "target_bler": _TARGET,
    }
    return evaluate_ranks(**(kwargs | overrides))


def test_every_array_is_indexed_by_ue_then_candidate_rank_then_allocation() -> None:
    """The shape contract Phase 2a and the trim both depend on."""
    rank_estimates = _evaluate()

    assert tuple(rank_estimates.mcs.shape) == (2, _LAYERS, _ALLOCS)
    assert tuple(rank_estimates.tbs.shape) == (2, _LAYERS, _ALLOCS)
    assert tuple(rank_estimates.sinr.shape) == (2, _LAYERS, _ALLOCS, _PRBS, _LAYERS)
    assert tuple(rank_estimates.effective_channel.shape) == (2, _ALLOCS, _PRBS, _PORTS, _LAYERS)


def test_a_candidate_rank_leaves_unused_layers_at_zero() -> None:
    """Entry ``r - 1`` describes ``r`` layers, so the rest must not be read."""
    rank_estimates = _evaluate()

    assert bool((rank_estimates.sinr[:, 0, ..., 1:] == 0).all())
    assert bool((rank_estimates.effective_channel[..., 1].abs().sum(-1) > 0).all())
    assert bool((rank_estimates.sinr[:, 1] > 0).all()), "the rank-2 candidate fills both layers"


def test_a_larger_olla_offset_raises_the_selected_mcs() -> None:
    """`olla_offsets` multiplies the SINR, so it moves with the MCS, not against it.

    The closed loop sets that direction: a NACK scales the offset down by
    ``step_dn`` and an ACK scales it up, so failed transmissions reduce the
    predicted SINR. A back-off *subtracted* in dB would read the other way round.
    """
    selected = [
        int(_evaluate(olla_weight=torch.full((2,), w)).mcs[0, 0, 0]) for w in (0.25, 1.0, 4.0)
    ]

    assert selected == sorted(selected), selected
    assert selected[0] < selected[-1], "an offset range of 16x has to move the MCS"


def test_rank_evaluation_reads_the_olla_offset_and_never_writes_it() -> None:
    """The offset is updated after receive; evaluating a rank must not advance it."""
    weight = torch.tensor([0.5, 2.0], dtype=REAL)
    before = weight.clone()

    _evaluate(olla_weight=weight)

    assert torch.equal(weight, before)


def test_every_prbs_beam_reaches_the_stored_channel() -> None:
    beams = _beams()
    changed = beams.clone()
    changed[:, :, :, 0, :] *= -1
    original = _evaluate(beams=beams)
    moved = _evaluate(beams=changed)
    torch.testing.assert_close(
        moved.effective_channel[:, :, 0], -original.effective_channel[:, :, 0]
    )
    torch.testing.assert_close(
        moved.effective_channel[:, :, 1:], original.effective_channel[:, :, 1:]
    )
    torch.testing.assert_close(original.sinr, moved.sinr)


def test_a_two_layer_cqi_is_converted_before_rank_evaluation() -> None:
    """Two UEs on one channel, reporting the same link at different ranks.

    Both reports use unit total power on the same aligned basis.
    """
    strong, weak = 4.0, 1.0
    one_layer = 10.0
    two_layer = one_layer * weak / strong / 2

    rank_estimates = _evaluate(
        beams=_beams(n_ue=1).expand(2, -1, -1, -1, -1).contiguous(),
        singular_values=_singular_values(strong, weak),
        wideband_cqi=torch.tensor([one_layer, two_layer], dtype=REAL),
        reported_rank=torch.tensor([1, 2]),
    )

    torch.testing.assert_close(rank_estimates.sinr[0], rank_estimates.sinr[1])
    assert torch.equal(rank_estimates.mcs[0], rank_estimates.mcs[1])


def test_each_tbs_estimate_covers_one_nominal_allocation() -> None:
    """The PHY table is indexed by allocation count, and each estimate covers one.

    Using the number of PRBs within an allocation would select the TBS for
    multiple allocations. A direct table lookup checks the intended count.
    """
    phy = default_phy_params()
    rank_estimates = _evaluate(phy=phy)

    mcs = int(rank_estimates.mcs[0, 0, 0])
    assert mcs >= 0, "the fixture has to select an MCS for this to mean anything"
    one_allocation = float(phy.tbs[mcs, 0, 0])
    assert float(rank_estimates.tbs[0, 0, 0]) == pytest.approx(one_allocation)
    assert one_allocation < float(phy.tbs[mcs, 0, _PRBS - 1]), (
        "a degenerate axis would make this test vacuous"
    )


@pytest.mark.parametrize("precoding_size_rbs", [1, 4, 16])
def test_the_vectorized_rank_evaluation_matches_a_naive_loop(precoding_size_rbs: int) -> None:
    """One UE, rank and allocation at a time, against the batched form."""
    beams = _beams(n_ue=3, seed=7)
    singular_values = _singular_values(3.0, 1.5, n_ue=3)
    cqi = torch.tensor([12.0, 6.0, 1.5], dtype=REAL)
    reported_rank = torch.tensor([1, 2, 1])
    olla = torch.tensor([1.0, 0.5, 2.0], dtype=REAL)
    phy = default_phy_params()

    rank_estimates = _evaluate(
        beams=beams,
        singular_values=singular_values,
        wideband_cqi=cqi,
        reported_rank=reported_rank,
        olla_weight=olla,
        precoding_size_rbs=precoding_size_rbs,
    )

    for ue in range(3):
        reported = int(reported_rank[ue])
        reference = (
            singular_values[ue].square().mean(dim=(-2, -1))[:reported].prod().pow(1 / reported)
        )
        for alloc in range(_ALLOCS):
            for rank in range(1, _LAYERS + 1):
                samples = []
                for prb in range(_PRBS):
                    gain = (
                        reported
                        * cqi[ue]
                        * singular_values[ue, :rank, prb, alloc].square()
                        / reference
                    )
                    channel = beams[ue, :, :rank, prb, alloc] * gain.sqrt()
                    center = (
                        prb // precoding_size_rbs
                    ) * precoding_size_rbs + precoding_size_rbs // 2
                    representative = beams[ue, :, :rank, center, alloc] * gain.sqrt()
                    samples.append(
                        post_rzf_sinr(channel, rzf_precoder(representative, _REG), olla[ue])
                    )
                samples = torch.stack(samples)
                mcs, tbs = ILLA.batched_pooled_sinr_to_mcs_to_tbs(
                    samples, rank, phy, target_bler=_TARGET, num_allocations=1
                )
                torch.testing.assert_close(
                    rank_estimates.sinr[ue, rank - 1, alloc, :, :rank], samples
                )
                assert int(rank_estimates.mcs[ue, rank - 1, alloc]) == int(mcs)
                assert float(rank_estimates.tbs[ue, rank - 1, alloc]) == pytest.approx(float(tbs))


def test_the_stored_effective_channel_is_the_one_rzf_was_run_on() -> None:
    """Phase 2b re-runs RZF jointly over a group, so it needs RZF's input.

    Column power is the full-power per-layer SINR the CQI and the singular
    values imply, which is the fixture's ``cqi * sigma_l**2 / sigma_0**2``. The
    precoder's power split and the OLLA weight belong to `sinr`, not here, so
    neither may appear in these columns.
    """
    rank_estimates = _evaluate()

    gains = rank_estimates.effective_channel.norm(dim=-2).square()
    expected = torch.tensor([[10.0, 2.5], [4.0, 1.0]], dtype=REAL)
    torch.testing.assert_close(gains, expected[:, None, None].expand_as(gains).contiguous())

    # The rank-2 precoder splits one power budget two ways, so the SINR a rank
    # achieves is strictly below the channel it was measured on.
    assert bool((rank_estimates.sinr[:, 1] < gains).all())


def test_precoding_blocks_can_span_several_nominal_allocations() -> None:
    beams = _beams()
    values = _singular_values(2.0, 1.0)
    original = _evaluate(beams=beams, singular_values=values, precoding_size_rbs=16)
    narrow_beams = beams.permute(0, 4, 3, 1, 2).reshape(2, 12, 4, _PORTS, _LAYERS)
    narrow_values = values.permute(0, 3, 2, 1).reshape(2, 12, 4, _LAYERS)
    regrouped = _evaluate(
        beams=narrow_beams.permute(0, 3, 4, 2, 1),
        singular_values=narrow_values.permute(0, 3, 2, 1),
        precoding_size_rbs=16,
    )
    torch.testing.assert_close(
        regrouped.effective_channel.flatten(1, 2), original.effective_channel.flatten(1, 2)
    )
    torch.testing.assert_close(regrouped.sinr.flatten(2, 3), original.sinr.flatten(2, 3))


def test_the_stored_effective_channel_does_not_move_with_the_olla_offset() -> None:
    """The offset scales the SINR a rank achieves, not the channel measured."""
    quiet = _evaluate(olla_weight=torch.full((2,), 0.25))
    loud = _evaluate(olla_weight=torch.full((2,), 4.0))

    torch.testing.assert_close(quiet.effective_channel, loud.effective_channel)
    assert not torch.equal(quiet.sinr, loud.sinr), "the offset still has to reach the SINR"


@pytest.mark.parametrize(
    "regularization", [0.0, -1e-6, -1.0, float("inf"), float("-inf"), float("nan")]
)
def test_the_regularization_must_be_positive_and_finite(regularization: float) -> None:
    with pytest.raises(ValueError, match="rzf_regularization must be positive and finite"):
        Scheduler(algorithm="baseline", parameters={"rzf_regularization": regularization})


def test_regularization_cancels_for_orthogonal_single_ue_modes() -> None:
    loose = _evaluate(regularization=1e-1)
    tight = _evaluate(regularization=1e-9)

    torch.testing.assert_close(loose.sinr, tight.sinr)
    assert torch.equal(loose.mcs, tight.mcs)


def test_allocation_count_changes_mcs_near_a_bler_threshold() -> None:
    rank_estimates = _evaluate(wideband_cqi=torch.full((2,), 3.125519, dtype=REAL))

    assert bool((rank_estimates.mcs[:, 0] == 5).all())


def test_rank_deficient_allocation_preserves_other_estimates() -> None:
    values = _singular_values(2.0, 1.0)
    reference = _evaluate(singular_values=values)
    values[0, 1, :, 0] = 0.0

    rank_estimates = _evaluate(singular_values=values)

    torch.testing.assert_close(rank_estimates.effective_channel[1], reference.effective_channel[1])
    torch.testing.assert_close(
        rank_estimates.effective_channel[0, 1:], reference.effective_channel[0, 1:]
    )
    assert not bool(rank_estimates.effective_channel[0, 0, ..., 1].any())
    assert rank_estimates.mcs[0, 1, 0] == -1
    assert rank_estimates.tbs[0, 1, 0] == 0
    torch.testing.assert_close(rank_estimates.sinr[0, 0], reference.sinr[0, 0])


@pytest.mark.parametrize("precoding_size_rbs", [1, 16])
def test_zero_cqi_keeps_all_outputs_finite_and_other_ues_unchanged(precoding_size_rbs: int) -> None:
    reference = _evaluate(precoding_size_rbs=precoding_size_rbs)
    rank_estimates = _evaluate(
        wideband_cqi=torch.tensor([0.0, 4.0], dtype=REAL), precoding_size_rbs=precoding_size_rbs
    )

    for field in ("effective_channel", "sinr", "mcs", "tbs"):
        actual = getattr(rank_estimates, field)
        expected = getattr(reference, field).clone()
        expected[0] = -1 if field == "mcs" else 0
        assert bool(torch.isfinite(actual).all())
        torch.testing.assert_close(actual, expected)


def test_all_zero_sounding_returns_finite_unschedulable_estimates() -> None:
    rank_estimates = _evaluate(singular_values=_singular_values(0.0, 0.0))

    for field in ("effective_channel", "sinr", "mcs", "tbs"):
        actual = getattr(rank_estimates, field)
        assert torch.equal(actual, torch.full_like(actual, -1 if field == "mcs" else 0))

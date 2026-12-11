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

"""Verify CQI rank-conversion arithmetic and input validation.

The reported rank is the number of spatial layers associated with the UE's
CQI. In this simulator, CQI is represented by a linear SINR value.
`per_layer_sinr` combines this value with the reported rank and SRS singular
values to estimate layer gains before transmit power is shared among layers.
`rank_adjusted_sinr` applies equal power sharing for a requested rank and
returns the geometric mean of the resulting layer SINRs. Both ranks use the
same total transmit-power budget.

These tests use specified CQI values and singular values to check power
scaling, conversion between ranks and back, array broadcasting, and input
validation. They also check the handling of zero singular values and verify
that a common attenuation of all singular values leaves the estimates unchanged.

The checks establish consistency with the conversion model. Comparisons with
feedback generated from channel fixtures are in `tests/feedback/test_feedback.py`.
Those tests examine agreement with SVD-based reports and differences caused by
codebook beam mismatch, which limit the model's accuracy.
"""

from __future__ import annotations

import pytest
import torch

from aerial_sls.scheduler.cqi import per_layer_sinr, rank_adjusted_sinr

REAL = torch.float32


def _singular_values(*values: float) -> torch.Tensor:
    """``(layer, 1)`` singular values, the trailing axis standing in for one UE."""
    return torch.tensor(values, dtype=REAL).reshape(-1, 1)


def test_equal_singular_values_change_cqi_with_the_power_split() -> None:
    """Both ranks share one total transmit-power budget."""
    equal = _singular_values(2.0, 2.0)
    reported = torch.tensor([[7.5]], dtype=REAL)

    for reported_rank, target_rank in ((1, 2), (2, 1), (1, 1), (2, 2)):
        adjusted = rank_adjusted_sinr(reported, equal, reported_rank, target_rank)
        assert float(adjusted) == pytest.approx(7.5 * reported_rank / target_rank)


def test_a_known_ratio_round_trips_through_the_per_layer_split() -> None:
    """A 2-layer CQI restated for 1 layer and back, on a 16x power ratio."""
    singular_values = _singular_values(4.0, 1.0)
    two_layer = torch.tensor([[8.0]], dtype=REAL)

    layers = per_layer_sinr(two_layer, singular_values, 2)
    one_layer = rank_adjusted_sinr(two_layer, singular_values, 2, 1)
    back = rank_adjusted_sinr(one_layer, singular_values, 1, 2)

    assert float((layers[0] * layers[1]).sqrt()) == pytest.approx(16.0)
    assert float(layers[0] / layers[1]) == pytest.approx(16.0)
    assert float(one_layer) == pytest.approx(64.0)
    assert float(back) == pytest.approx(8.0)


def test_equivalent_reports_recover_the_same_full_power_gains() -> None:
    """Changing report rank also changes the CQI's transmit-power split."""
    singular_values = _singular_values(3.0, 0.5)
    one_layer = torch.tensor([[9.0]], dtype=REAL)
    two_layer = rank_adjusted_sinr(one_layer, singular_values, 1, 2)

    assert torch.allclose(
        per_layer_sinr(one_layer, singular_values, 1),
        per_layer_sinr(two_layer, singular_values, 2),
    )


def test_a_rank_one_report_supports_a_second_layer_gain_estimate() -> None:
    """A rank-one CQI and SRS singular values also give a gain estimate for layer two."""
    layers = per_layer_sinr(torch.tensor([[10.0]], dtype=REAL), _singular_values(2.0, 1.0), 1)

    assert float(layers[0]) == pytest.approx(10.0)
    assert float(layers[1]) == pytest.approx(2.5)  # 10 * (1/2)^2


@pytest.mark.parametrize("rank_dtype", [torch.long, REAL])
def test_ranks_may_vary_per_ue(rank_dtype: torch.dtype) -> None:
    """Reports arrive per UE, so the reported rank is data, not a loop bound."""
    singular_values = torch.tensor([[4.0, 4.0], [1.0, 1.0]], dtype=REAL)  # (layer, UE)
    reported = torch.tensor([8.0, 64.0], dtype=REAL)

    adjusted = rank_adjusted_sinr(
        reported,
        singular_values,
        torch.tensor([2, 1], dtype=rank_dtype),
        torch.tensor(2, dtype=rank_dtype),
    )

    # One channel and one rank-2 truth, reached from two different reported ranks.
    assert float(adjusted[0]) == pytest.approx(8.0)
    assert float(adjusted[1]) == pytest.approx(8.0)


def test_the_allocation_axis_rides_along() -> None:
    """The conversion is per report value, so frequency broadcasts untouched."""
    singular_values = torch.tensor([[[4.0, 4.0]], [[1.0, 1.0]]], dtype=REAL)  # (layer, UE, alloc)
    reported = torch.tensor([[8.0, 2.0]], dtype=REAL)

    adjusted = rank_adjusted_sinr(reported, singular_values, 2, 1)

    assert adjusted.shape == (1, 2)
    assert torch.allclose(adjusted, torch.tensor([[64.0, 16.0]], dtype=REAL))


def test_a_rank_outside_the_layers_on_hand_is_rejected() -> None:
    singular_values = _singular_values(2.0, 1.0)
    reported = torch.tensor([[1.0]], dtype=REAL)

    with pytest.raises(ValueError, match="reported_rank must be in"):
        per_layer_sinr(reported, singular_values, 3)
    with pytest.raises(ValueError, match="reported_rank must be in"):
        per_layer_sinr(reported, singular_values, 0)
    with pytest.raises(ValueError, match="target_rank must be in"):
        rank_adjusted_sinr(reported, singular_values, 1, 3)


@pytest.mark.parametrize("as_tensor", [False, True], ids=["scalar", "tensor"])
@pytest.mark.parametrize(
    "rank", [1.5, 2.5, True, False, float("nan"), float("inf"), float("-inf"), 1 + 0j]
)
def test_ranks_require_finite_non_boolean_integer_values(
    rank: float | bool | complex, as_tensor: bool
) -> None:
    singular_values = _singular_values(2.0, 1.0)
    reported = torch.tensor([1.0], dtype=REAL)
    input_rank = torch.tensor([rank]) if as_tensor else rank

    with pytest.raises(ValueError, match="reported_rank must contain.*integer values"):
        per_layer_sinr(reported, singular_values, input_rank)  # ty: ignore[invalid-argument-type]  # Reject invalid scalar rank.
    with pytest.raises(ValueError, match="reported_rank must contain.*integer values"):
        rank_adjusted_sinr(reported, singular_values, input_rank, 1)  # ty: ignore[invalid-argument-type]  # Reject invalid scalar rank.
    with pytest.raises(ValueError, match="target_rank must contain.*integer values"):
        rank_adjusted_sinr(reported, singular_values, 1, input_rank)  # ty: ignore[invalid-argument-type]  # Reject invalid scalar rank.


def test_a_fractional_rank_between_integer_extrema_is_rejected() -> None:
    singular_values = _singular_values(2.0, 1.0).expand(-1, 3)
    reported = torch.ones(3, dtype=REAL)
    ranks = torch.tensor([1.0, 1.5, 2.0], dtype=REAL)

    with pytest.raises(ValueError, match="reported_rank must contain.*integer values"):
        per_layer_sinr(reported, singular_values, ranks)
    with pytest.raises(ValueError, match="target_rank must contain.*integer values"):
        rank_adjusted_sinr(reported, singular_values, 1, ranks)


def test_a_fractional_scalar_is_checked_before_tensor_rounding() -> None:
    with pytest.raises(ValueError, match="reported_rank must contain.*integer values"):
        per_layer_sinr(torch.tensor([1.0], dtype=REAL), _singular_values(2.0, 1.0), 1.00000001)  # ty: ignore[invalid-argument-type]  # Reject fractional scalar rank.


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_an_unusable_singular_value_is_rejected_rather_than_producing_a_nan(bad: float) -> None:
    reported = torch.tensor([[1.0]], dtype=REAL)
    with pytest.raises(ValueError, match="singular values must be nonnegative and finite"):
        per_layer_sinr(reported, _singular_values(1.0, bad), 1)
    with pytest.raises(ValueError, match="singular values must be nonnegative and finite"):
        rank_adjusted_sinr(reported, _singular_values(1.0, bad), 1, 2)


def test_zero_second_mode_keeps_the_rank_one_gain() -> None:
    values = _singular_values(1.0, 0.0)
    q = torch.tensor([10.0], dtype=REAL)

    torch.testing.assert_close(per_layer_sinr(q, values, 1), _singular_values(10.0, 0.0))
    assert float(rank_adjusted_sinr(q, values, 1, 2)) == 0.0


@pytest.mark.parametrize("values,rank", [((0.0, 0.0), 1), ((1.0, 0.0), 2)])
def test_missing_normalization_reference_returns_zero_gains(
    values: tuple[float, float], rank: int
) -> None:
    gains = per_layer_sinr(torch.tensor([10.0], dtype=REAL), _singular_values(*values), rank)

    assert torch.equal(gains, torch.zeros_like(gains))


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_nonphysical_cqi_is_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match="reported SINR must be nonnegative and finite"):
        per_layer_sinr(torch.tensor([bad], dtype=REAL), _singular_values(2.0, 1.0), 1)


def test_common_channel_attenuation_does_not_underflow_the_ratio() -> None:
    q = torch.tensor([5.0], dtype=REAL)
    values = _singular_values(2.0, 1.0)

    torch.testing.assert_close(per_layer_sinr(q, values * 1e-30, 2), per_layer_sinr(q, values, 2))

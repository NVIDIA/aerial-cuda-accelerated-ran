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

"""Joint RZF uses stored channels and exact frequency overlaps without changing state."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import pytest
import torch

from aerial_sls.api import Scheduler
from aerial_sls.link_adaptation.illa import ILLA
from aerial_sls.phy import default_phy_params
from aerial_sls.scheduler.baseline.frequency import nominal_overlaps
from aerial_sls.scheduler.baseline.group_evaluation import (
    AllocationEvaluation,
    ChannelErrorAdjustment,
    evaluate_allocation,
)
from aerial_sls.scheduler.baseline.groups import AllocationGroup, AllocationMember
from aerial_sls.scheduler.baseline.rank_evaluation import RankEstimates
from aerial_sls.scheduler.baseline.scheduler import BaselinePfScheduler

from .test_harq_layout import _transmission
from .test_pairing import _process_state, _retain
from .test_writeback import _finalize, _group, _prepared

COMPLEX = torch.complex64
REAL = torch.float32


def _fixture() -> tuple[AllocationGroup, RankEstimates, torch.Tensor]:
    channel = torch.zeros(2, 3, 16, 4, 2, dtype=COMPLEX)
    channel[1, :, :, 0, 0] = torch.tensor([6, 3j, -9], dtype=COMPLEX)[:, None]
    channel[1, :, :, 1, 1] = 3
    channel[0, :, :, 2, 0] = 4
    estimates = RankEstimates(
        channel,
        torch.full((2, 2, 3, 16, 2), float("nan"), dtype=REAL),
        torch.full((2, 2, 3), 28, dtype=torch.long),
        torch.full((2, 2, 3), float("nan"), dtype=REAL),
    )
    group = AllocationGroup(
        8,
        32,
        (AllocationMember(7, 1, 3, 2, 100), AllocationMember(1, 0, 5, 1, 100)),
        nominal_overlaps(8, 32, allocation_size_rbs=16, max_rbs_scheduled=48),
    )
    offsets = torch.full((8, 4), 10.0, dtype=REAL)
    offsets[7, 1] = 0.5
    offsets[1, 1] = 2
    return group, estimates, offsets


def _evaluate(
    group: AllocationGroup,
    estimates: RankEstimates,
    offsets: torch.Tensor,
    *,
    regularization: float = 1e-6,
    ce_error_adjust: ChannelErrorAdjustment | None = None,
) -> AllocationEvaluation | None:
    return evaluate_allocation(
        group,
        estimates,
        olla_offsets=offsets,
        delivered_average=torch.arange(1, offsets.shape[0] + 1, dtype=REAL),
        illa=ILLA(),
        phy=default_phy_params(),
        target_bler=0.1,
        regularization=regularization,
        ce_error_adjust=ce_error_adjust
        if ce_error_adjust is not None
        else BaselinePfScheduler().ce_error_adjust,
    )


def test_joint_power_olla_and_frequency_weighting_follow_layers_and_global_ue_ids() -> None:
    group, estimates, offsets = _fixture()
    channel_before = estimates.effective_channel.clone()
    offsets_before = offsets.clone()

    result = _evaluate(group, estimates, offsets)

    assert result is not None
    assert result.group is group
    assert result.precoder.shape == (32, 4, 3)
    assert result.sinr.shape == (32, 3)
    expected_sinr = torch.tensor(
        [[6, 1.5, 32 / 3], [1.5, 1.5, 32 / 3], [13.5, 1.5, 32 / 3]], dtype=REAL
    )
    expected_sinr = expected_sinr.repeat_interleave(torch.tensor([8, 16, 8]), dim=0)
    torch.testing.assert_close(result.sinr, expected_sinr)
    expected_harq_sinr = torch.tensor(
        [[12, 3, 16 / 3], [3, 3, 16 / 3], [27, 3, 16 / 3]], dtype=REAL
    )
    expected_harq_sinr = expected_harq_sinr.repeat_interleave(torch.tensor([8, 16, 8]), dim=0)
    torch.testing.assert_close(result.harq_sinr, expected_harq_sinr)
    expected_precoder = torch.zeros(32, 4, 3, dtype=COMPLEX)
    expected_precoder[:, 0, 0] = torch.tensor([1, 1j, -1], dtype=COMPLEX).repeat_interleave(
        torch.tensor([8, 16, 8])
    ) / math.sqrt(3)
    expected_precoder[:, 1, 1] = 1 / math.sqrt(3)
    expected_precoder[:, 2, 2] = 1 / math.sqrt(3)
    torch.testing.assert_close(result.precoder, expected_precoder)
    samples = expected_sinr
    for index, (start, stop) in enumerate([(0, 2), (2, 3)]):
        mcs, tbs = ILLA.batched_pooled_sinr_to_mcs_to_tbs(
            samples[:, start:stop],
            stop - start,
            default_phy_params(),
            target_bler=0.1,
            num_physical_prbs=32,
        )
        assert result.supported_mcs[index] == mcs
        assert result.supported_tbs[index] == tbs
    torch.testing.assert_close(estimates.effective_channel, channel_before, rtol=0, atol=0)
    torch.testing.assert_close(offsets, offsets_before, rtol=0, atol=0)
    assert result.sum_pf == pytest.approx(
        float(result.supported_tbs[0]) / 8 + float(result.supported_tbs[1]) / 2
    )


def test_concrete_scheduler_adjusts_supported_rates_and_preserves_unweighted_harq_sinr() -> None:
    class CompensatedScheduler(BaselinePfScheduler):
        def ce_error_adjust(
            self, sinr_post_zf: torch.Tensor, srs_sinr: torch.Tensor | None, band: list[int]
        ) -> torch.Tensor:
            assert srs_sinr is None
            assert band == [0] * 8 + [1] * 16 + [2] * 8
            return sinr_post_zf * 0.5

    group, estimates, offsets = _fixture()
    unadjusted = _evaluate(group, estimates, offsets)
    adjusted = _evaluate(
        group, estimates, offsets, ce_error_adjust=CompensatedScheduler().ce_error_adjust
    )

    assert unadjusted is not None and adjusted is not None
    torch.testing.assert_close(adjusted.harq_sinr, unadjusted.harq_sinr, rtol=0, atol=0)
    torch.testing.assert_close(adjusted.sinr, unadjusted.sinr * 0.5)
    assert bool((adjusted.supported_mcs < unadjusted.supported_mcs).all())
    assert bool((adjusted.supported_tbs < unadjusted.supported_tbs).all())
    assert adjusted.sum_pf < unadjusted.sum_pf


@pytest.mark.parametrize("correlation,gain", [(1.0, 4.0), (0.8, 100.0)])
def test_collinear_users_keep_residual_interference_instead_of_reusing_su_sinr(
    correlation: float, gain: float
) -> None:
    """Check joint SINR against the scalar inverse of a symmetric two-layer Gram matrix.

    Args:
        correlation: Normalized channel overlap of the two single-layer UEs.
        gain: Equal full-power channel gain for each UE, in linear units.
    """
    group, estimates, offsets = _fixture()
    group = replace(group, members=tuple(replace(m, rank=1) for m in group.members))
    estimates.effective_channel.zero_()
    estimates.effective_channel[1, :, :, 0, 0] = math.sqrt(gain)
    estimates.effective_channel[0, :, :, 0, 0] = math.sqrt(gain) * correlation
    estimates.effective_channel[0, :, :, 1, 0] = math.sqrt(gain * (1 - correlation**2))
    offsets.fill_(1)
    values = []
    for overrides in ({}, {"rzf_regularization": 0.1}):
        config = Scheduler(algorithm="baseline", parameters=overrides)
        coefficient = config.parameters.rzf_regularization
        result = _evaluate(group, estimates, offsets, regularization=coefficient)

        assert result is not None
        assert bool(torch.isfinite(result.precoder).all())
        loading = 2 * coefficient
        norm_squared = (1 + loading) ** 2 + correlation**2 - 2 * (1 + loading) * correlation**2
        desired = (gain / 2) * (1 + loading - correlation**2) ** 2 / norm_squared
        interference = (gain / 2) * (correlation * loading) ** 2 / norm_squared
        expected = desired / (1 + interference)
        torch.testing.assert_close(result.sinr, torch.full((32, 2), expected, dtype=REAL))
        values.append(result.sinr)
    if correlation < 1:
        assert not torch.allclose(values[0], values[1])
    else:
        torch.testing.assert_close(values[0], torch.full((32, 2), 2 / 3, dtype=REAL))
        assert _evaluate(group, estimates, offsets, regularization=1e-30) is None


def test_recomputed_supported_rates_do_not_replace_original_harq_parameters() -> None:
    group, estimates, offsets = _fixture()
    original = _transmission(7, 3, [32])
    harq = _process_state()
    _retain(harq, original, rank=2, mcs=9)
    group = replace(
        group,
        members=(
            replace(
                group.members[0],
                harq=original.identity,
                original_allocation_index=0,
                bits_per_prb=0,
            ),
            group.members[1],
        ),
    )

    result = _evaluate(group, estimates, offsets)

    assert result is not None
    assert result.group.members[0].harq == original.identity
    assert harq.allocation_history is not None
    assert harq.allocation_history.get(original.identity) is original
    assert tuple(
        float(getattr(harq, name)[7, 3]) for name in ("rank", "mcs", "coded_tbs", "payload_bits")
    ) == (2, 9, 500, 450)
    assert float(result.supported_tbs[0]) != float(harq.coded_tbs[7, 3])


@pytest.mark.parametrize("invalid_gain", [0.0, float("nan"), float("inf")])
def test_unusable_channel_rejects_joint_evaluation_before_rzf(
    monkeypatch: pytest.MonkeyPatch, invalid_gain: float
) -> None:
    group, estimates, offsets = _fixture()
    estimates.effective_channel[1, 1, 0, :, 1] = invalid_gain

    def reject_solver(*args: Any, **kwargs: Any) -> None:
        pytest.fail("a zero or nonfinite channel column cannot be normalized")

    monkeypatch.setattr("aerial_sls.scheduler.baseline.precoding.rzf_precoder", reject_solver)

    assert _evaluate(group, estimates, offsets) is None


def test_weak_finite_channel_can_return_zero_rates_without_invalid_solver_output() -> None:
    group, estimates, offsets = _fixture()
    estimates.effective_channel.mul_(1e-3)

    result = _evaluate(group, estimates, offsets)

    assert result is not None
    assert bool(torch.isfinite(result.sinr).all())
    assert result.supported_mcs.tolist() == [-1, -1]
    assert result.supported_tbs.tolist() == [0, 0]


def test_single_user_writeback_uses_the_joint_evaluation() -> None:
    context, result = _prepared()
    group = _group(context.params)
    p = context.params

    assert result is not None
    assert p.phy is not None
    evaluation = evaluate_allocation(
        group,
        result.policy_state.rank_estimates,
        olla_offsets=context.link.olla_offsets,
        delivered_average=context.link.pf_average_tbs,
        illa=context.illa,
        phy=p.phy,
        regularization=p.scheduler.parameters.rzf_regularization,
        target_bler=p.target_bler_pdsch,
        ce_error_adjust=BaselinePfScheduler().ce_error_adjust,
    )
    _finalize(context, result, [group])

    assert evaluation is not None
    schedule = context.link.schedule
    assert evaluation.supported_mcs[0] == schedule.mcs[0, 0, 0, 0]
    assert evaluation.supported_tbs[0] == schedule.tbs[0, 0, 0, 0]
    assert schedule.frequency_instances is not None
    torch.testing.assert_close(
        evaluation.precoder, torch.cat([i.precoder for i in schedule.frequency_instances[0]])
    )

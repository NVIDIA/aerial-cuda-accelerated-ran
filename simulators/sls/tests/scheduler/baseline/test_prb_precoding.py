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

"""PRB-specific beams, channel strengths, and occupied resources determine rates."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from aerial_sls.link_adaptation.illa import ILLA
from aerial_sls.phy import default_phy_params
from aerial_sls.scheduler.baseline import precoding
from aerial_sls.scheduler.baseline.frequency import nominal_overlaps
from aerial_sls.scheduler.baseline.group_evaluation import AllocationEvaluation, evaluate_allocation
from aerial_sls.scheduler.baseline.groups import AllocationGroup, AllocationMember
from aerial_sls.scheduler.baseline.rank_evaluation import RankEstimates, evaluate_ranks
from aerial_sls.scheduler.baseline.scheduler import BaselinePfScheduler


def _estimates(*, varying_power: bool = False, amplitude: float = 1.0) -> RankEstimates:
    angles = torch.arange(32, dtype=torch.float32) * 0.13
    first = torch.stack((angles.cos(), angles.sin()), dim=-1)
    second = torch.stack((-angles.sin(), angles.cos()), dim=-1)
    beams = (
        torch.stack((first, second)).to(torch.complex64).reshape(2, 2, 16, 2).permute(0, 3, 2, 1)
    )
    values = torch.ones(2, 1, 16, 2, dtype=torch.float32)
    if varying_power:
        values[:, :, :8] = 3
    return evaluate_ranks(
        beams=beams[:, :, None],
        singular_values=values * amplitude,
        wideband_cqi=torch.full((2,), 20.0, dtype=torch.float32),
        reported_rank=torch.ones(2, dtype=torch.long),
        olla_weight=torch.ones(2, dtype=torch.float32),
        illa=ILLA(),
        phy=default_phy_params(),
        max_rank=1,
        regularization=1e-6,
        target_bler=0.1,
    )


def _evaluate(
    estimates: RankEstimates,
    *,
    start: int = 8,
    length: int = 20,
    members: tuple[int, ...] = (0, 1),
    offsets: torch.Tensor | None = None,
    precoding_size_rbs: int = 1,
) -> AllocationEvaluation | None:
    group = AllocationGroup(
        start,
        length,
        tuple(AllocationMember(ue, ue, 0, 1, 0) for ue in members),
        nominal_overlaps(start, length, allocation_size_rbs=16, max_rbs_scheduled=32),
    )
    return evaluate_allocation(
        group,
        estimates,
        olla_offsets=torch.ones(2, 2, dtype=torch.float32) if offsets is None else offsets,
        delivered_average=torch.ones(2, dtype=torch.float32),
        illa=ILLA(),
        phy=default_phy_params(),
        regularization=1e-6,
        target_bler=0.1,
        ce_error_adjust=BaselinePfScheduler().ce_error_adjust,
        precoding_size_rbs=precoding_size_rbs,
    )


def test_joint_beams_follow_channel_rotation_inside_nominal_groups() -> None:
    estimates = _estimates()
    result = _evaluate(estimates)
    assert result is not None
    assert result.precoder.shape == (20, 2, 2)
    torch.testing.assert_close(result.harq_sinr, torch.full((20, 2), 10.0, dtype=torch.float32))
    torch.testing.assert_close(
        result.precoder.abs().square().sum(dim=(-2, -1)), torch.ones(20, dtype=torch.float32)
    )
    assert not torch.allclose(result.precoder[0], result.precoder[1])
    channels = estimates.effective_channel.flatten(1, 2)[:, 8:28].squeeze(-1).permute(1, 2, 0)
    coupling = channels.mH @ result.precoder
    torch.testing.assert_close(
        coupling.abs().square(), 10 * torch.eye(2, dtype=torch.float32).expand(20, -1, -1)
    )
    repeated = result.precoder[8].expand_as(result.precoder)
    assert float((channels.mH @ repeated)[:, 0, 1].abs().square().max()) > 1


@pytest.mark.parametrize(
    ("size", "centers"),
    [
        (1, list(range(3, 21))),
        (2, [3] + [p for p in range(5, 20, 2) for _ in range(2)] + [20]),
        (4, [3] + [6] * 4 + [10] * 4 + [14] * 4 + [18] * 4 + [20]),
        (8, [5] * 5 + [12] * 8 + [18] * 5),
        (16, [9] * 13 + [18] * 5),
    ],
)
def test_precoding_blocks_use_clipped_centers_but_keep_per_prb_sinr(
    monkeypatch: pytest.MonkeyPatch, size: int, centers: list[int]
) -> None:
    estimates = _estimates()
    solved = []
    rzf = precoding.rzf_precoder

    def capture_solve(channel: torch.Tensor, regularization: float) -> torch.Tensor:
        solved.append(channel.shape[0])
        return rzf(channel, regularization)

    monkeypatch.setattr(precoding, "rzf_precoder", capture_solve)
    result = _evaluate(estimates, start=3, length=18, precoding_size_rbs=size)
    assert result is not None
    channel = estimates.effective_channel.flatten(1, 2).squeeze(-1).permute(1, 2, 0)
    expected_precoder = channel[centers] / (40**0.5)
    torch.testing.assert_close(result.precoder, expected_precoder)
    assert solved == [len(set(centers))]
    coupling = (channel[3:21].mH @ expected_precoder).abs().square()
    signal = coupling.diagonal(dim1=-2, dim2=-1)
    expected_sinr = signal / (1 + coupling.sum(-1) - signal)
    torch.testing.assert_close(result.harq_sinr, expected_sinr)
    if size > 1:
        assert float(result.harq_sinr.min()) < 9
        assert float(result.harq_sinr.max()) == pytest.approx(10, rel=1e-5)


@pytest.mark.parametrize("amplitude", [1e-20, 1.0, 1e20])
def test_one_wideband_scale_preserves_frequency_fades(amplitude: float) -> None:
    estimates = _estimates(varying_power=True, amplitude=amplitude)
    gains = estimates.effective_channel.abs().square().sum(-2)
    expected = torch.tensor([36.0] * 8 + [4.0] * 8, dtype=torch.float32)
    torch.testing.assert_close(gains, expected[None, None, :, None].expand_as(gains))
    torch.testing.assert_close(
        gains.mean(dim=(1, 2)), torch.full((2, 1), 20.0, dtype=torch.float32)
    )
    mcs, tbs = ILLA.batched_pooled_sinr_to_mcs_to_tbs(
        expected[:, None], 1, default_phy_params(), target_bler=0.1
    )
    assert bool((estimates.mcs == mcs).all())
    assert bool((estimates.tbs == tbs).all())


def test_partial_allocation_uses_only_its_occupied_prb_channels() -> None:
    estimates = _estimates(varying_power=True)
    result = _evaluate(estimates)
    changed = replace(estimates, effective_channel=estimates.effective_channel.clone())
    changed.effective_channel[:, 0, :8] = float("nan")
    changed.effective_channel[:, 1, 12:] = float("nan")
    cropped = _evaluate(changed)
    assert result is not None and cropped is not None
    torch.testing.assert_close(cropped.precoder, result.precoder)
    torch.testing.assert_close(cropped.sinr, result.sinr)
    expected = torch.tensor([2.0] * 8 + [18.0] * 8 + [2.0] * 4, dtype=torch.float32)
    torch.testing.assert_close(result.sinr, expected[:, None].expand(-1, 2))
    mcs, tbs = ILLA.batched_pooled_sinr_to_mcs_to_tbs(
        expected[:, None], 1, default_phy_params(), target_bler=0.1, num_physical_prbs=20
    )
    assert bool((result.supported_mcs == mcs).all())
    assert bool((result.supported_tbs == tbs).all())


def test_olla_is_applied_once_per_member_and_harq_uses_unadjusted_samples() -> None:
    estimates = _estimates()
    offsets = torch.tensor([[9.0, 0.5], [8.0, 2.0]], dtype=torch.float32)
    original = offsets.clone()
    result = _evaluate(estimates, offsets=offsets)
    assert result is not None
    torch.testing.assert_close(
        result.sinr, torch.tensor([5.0, 20.0], dtype=torch.float32).expand(20, -1)
    )
    torch.testing.assert_close(
        result.member_sinr_by_prb(0, harq=True), torch.full((20, 1), 10.0, dtype=torch.float32)
    )
    torch.testing.assert_close(offsets, original)


def test_single_user_rank_evaluation_matches_group_evaluation() -> None:
    estimates = _estimates(varying_power=True)
    result = _evaluate(estimates, start=0, length=16, members=(0,))
    assert result is not None
    torch.testing.assert_close(result.sinr, estimates.sinr[0, 0, 0])
    assert result.supported_mcs[0] == estimates.mcs[0, 0, 0]
    assert result.supported_tbs[0] == estimates.tbs[0, 0, 0]


@pytest.mark.parametrize("precoding_size_rbs", [1, 8])
def test_mu_sinr_matches_reception_on_the_original_two_antenna_channel(
    precoding_size_rbs: int,
) -> None:
    generator = torch.Generator(device=torch.empty(()).device).manual_seed(42)
    raw = torch.randn(2, 16, 2, 4, dtype=torch.complex64, generator=generator)
    _, values, vh = torch.linalg.svd(raw, full_matrices=False)
    noise = 2.0
    estimates = evaluate_ranks(
        beams=vh.mH.permute(0, 2, 3, 1)[..., None],
        singular_values=values.permute(0, 2, 1)[..., None],
        wideband_cqi=values[..., 0].square().mean(-1) / noise,
        reported_rank=torch.ones(2, dtype=torch.long),
        olla_weight=torch.ones(2, dtype=torch.float32),
        illa=ILLA(),
        phy=default_phy_params(),
        max_rank=2,
        regularization=0.1,
        target_bler=0.1,
    )
    result = _evaluate(estimates, start=0, length=16, precoding_size_rbs=precoding_size_rbs)
    assert result is not None
    for ue in range(2):
        projected = raw[ue] @ result.precoder
        own = projected[..., ue : ue + 1]
        other = projected[..., 1 - ue : 2 - ue]
        covariance = other @ other.mH + noise * torch.eye(2, dtype=torch.complex64)
        gram = own.mH @ torch.linalg.solve(covariance, own)
        expected = gram[..., 0, 0].real
        torch.testing.assert_close(result.harq_sinr[:, ue], expected)

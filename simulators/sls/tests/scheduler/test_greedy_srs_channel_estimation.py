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

"""Check CSI-RS scaling and PRB-resolved reception with fixed greedy beams."""

from __future__ import annotations

import pytest
import torch

from aerial_sls.scheduler.greedy.channel_estimation import (
    csirs_quality,
    fixed_precoder_sinr,
    scaled_srs_channel,
)


def _beams(
    n_ue: int = 1, n_prb: int = 2, n_alloc: int = 2, dtype: torch.dtype = torch.complex128
) -> torch.Tensor:
    return (
        torch.eye(2, dtype=dtype)[None, :, :, None, None].expand(n_ue, 2, 2, n_prb, n_alloc).clone()
    )


def test_csirs_quality_selects_reported_rank_and_pools_only_its_layers() -> None:
    sinr = torch.zeros(2, 2, 2, 2, dtype=torch.float64)
    sinr[0, 0, :, 0] = torch.tensor([3.0, 5.0])
    sinr[1, :, :, 1] = torch.tensor([[4.0, 9.0], [16.0, 25.0]])
    sinr[0, 1, :, 0] = float("nan")
    quality = csirs_quality(sinr, torch.tensor([1, 2]))
    torch.testing.assert_close(quality, torch.tensor([[3.0, 5.0], [8.0, 15.0]], dtype=sinr.dtype))


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_per_allocation_quality_preserves_prb_strengths_and_relative_modes(
    dtype: torch.dtype,
) -> None:
    beams = _beams(dtype=dtype)
    real = beams.real.dtype
    singular_values = torch.tensor(
        [[[[1.0, 2.0], [3.0, 2.0]], [[0.5, 1.0], [1.5, 1.0]]]], dtype=real
    )
    channel = scaled_srs_channel(
        beams, singular_values, torch.tensor([[8.0, 18.0]], dtype=real), torch.tensor([2])
    )
    power = channel.abs().square().sum(-2)
    mean_layer_sinr = power.mean(dim=2) / 2
    torch.testing.assert_close(
        mean_layer_sinr, torch.tensor([[[16.0, 4.0], [36.0, 9.0]]], dtype=real)
    )
    torch.testing.assert_close(power[0, 0, 1] / power[0, 0, 0], torch.full((2,), 9.0, dtype=real))
    assert channel.dtype == dtype
    assert channel.shape == (1, 2, 2, 2, 2)


@pytest.mark.parametrize("attenuation", [0.01, 1e-24])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_per_allocation_scaling_removes_only_each_allocations_common_attenuation(
    attenuation: float, dtype: torch.dtype
) -> None:
    beams = _beams(dtype=dtype)
    singular_values = torch.ones(1, 2, 2, 2, dtype=beams.real.dtype)
    singular_values[..., 1] *= attenuation
    channel = scaled_srs_channel(beams, singular_values, torch.full((1, 2), 5.0), torch.tensor([1]))
    torch.testing.assert_close(channel[:, 0], channel[:, 1])
    assert channel[:, 1].abs().square().sum() > 0


def test_wideband_quality_sets_band_level_and_retains_frequency_attenuation() -> None:
    beams = _beams()
    singular_values = torch.tensor(
        [[[[1.0, 2.0], [3.0, 4.0]], [[0.5, 1.0], [1.5, 2.0]]]], dtype=beams.real.dtype
    )
    quality = torch.tensor([6.0], dtype=beams.real.dtype)
    rank = torch.tensor([2])
    channel = scaled_srs_channel(beams, singular_values, quality, rank, cqi_granularity="wideband")
    expected = torch.tensor(
        [
            [
                [[[1.0, 0.0], [0.0, 0.5]], [[3.0, 0.0], [0.0, 1.5]]],
                [[[2.0, 0.0], [0.0, 1.0]], [[4.0, 0.0], [0.0, 2.0]]],
            ]
        ],
        dtype=beams.dtype,
    ) * (3.2**0.5)
    torch.testing.assert_close(channel, expected)
    torch.testing.assert_close(
        channel.abs().square().sum(-2).mean(dim=(1, 2)),
        torch.tensor([[24.0, 6.0]], dtype=beams.real.dtype),
    )
    torch.testing.assert_close(channel[0, 1, 1] / 4, channel[0, 0, 0])


def test_zero_modes_and_zero_quality_produce_finite_channels() -> None:
    beams = _beams(n_ue=3)
    singular_values = torch.ones(3, 2, 2, 2, dtype=torch.float64)
    singular_values[:, 1] = 0
    channel = scaled_srs_channel(
        beams,
        singular_values,
        torch.tensor([[3.0, 3.0], [3.0, 3.0], [0.0, 0.0]]),
        torch.tensor([1, 2, 1]),
    )
    assert torch.isfinite(channel).all()
    assert torch.count_nonzero(channel[0, ..., 0]) > 0
    assert torch.count_nonzero(channel[0, ..., 1]) == 0
    assert torch.count_nonzero(channel[1:]) == 0


def test_rank_one_quality_retains_second_mode_for_rank_two_harq() -> None:
    channel = scaled_srs_channel(
        _beams(),
        torch.ones(1, 2, 2, 2),
        torch.full((1, 2), 12.0),
        torch.tensor([1]),
    )
    torch.testing.assert_close(
        channel.abs().square().sum(-2), torch.full((1, 2, 2, 2), 12.0, dtype=torch.float64)
    )


def test_fixed_beams_expose_interference_away_from_the_selected_prb() -> None:
    first = torch.tensor([[[4.0], [0.0]], [[4.0], [4.0]]], dtype=torch.complex128)
    second = torch.tensor([[[0.0], [4.0]], [[0.0], [4.0]]], dtype=torch.complex128)
    precoder = torch.eye(2, dtype=torch.complex128) / 2**0.5
    sinr = fixed_precoder_sinr([first, second], [1, 1], precoder)
    torch.testing.assert_close(
        sinr, torch.tensor([[8.0, 8.0], [8.0 / 9.0, 8.0]], dtype=torch.float64)
    )


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_all_receive_modes_and_other_users_layers_enter_mmse_covariance(dtype: torch.dtype) -> None:
    first = torch.tensor([[[2.0, 0.0], [0.0, 3.0]]], dtype=dtype)
    second = torch.tensor([[[0.0], [2.0]]], dtype=dtype)
    precoder = torch.eye(2, dtype=dtype) / 2**0.5
    sinr = fixed_precoder_sinr([first, second], [1, 1], precoder)
    torch.testing.assert_close(sinr, torch.full((1, 2), 2.0, dtype=first.real.dtype))


def test_fixed_precoder_supports_batched_trials_with_broadcast_channels() -> None:
    channel = torch.tensor([[[4.0], [0.0]], [[4.0], [4.0]]], dtype=torch.complex128)
    precoder = torch.eye(2, dtype=torch.complex128)[:, :, None]
    sinr = fixed_precoder_sinr([channel], [1], precoder)
    torch.testing.assert_close(
        sinr, torch.tensor([[[16.0], [16.0]], [[0.0], [16.0]]], dtype=torch.float64)
    )


def test_fixed_precoder_broadcasts_mixed_member_batches() -> None:
    first = torch.tensor([[[4.0], [0.0]], [[4.0], [4.0]]], dtype=torch.complex128)
    second = torch.tensor([[[0.0], [4.0]], [[0.0], [4.0]]], dtype=torch.complex128)
    batched = first * torch.tensor([1.0, 2.0, 3.0])[:, None, None, None]
    precoder = torch.eye(2, dtype=torch.complex128) / 2**0.5
    actual = fixed_precoder_sinr([batched, second], [1, 1], precoder)
    expected = torch.stack(
        [fixed_precoder_sinr([trial, second], [1, 1], precoder) for trial in batched]
    )
    torch.testing.assert_close(actual, expected)
    with pytest.raises(ValueError, match="batch shapes must broadcast"):
        fixed_precoder_sinr([batched, second.expand(2, -1, -1, -1)], [1, 1], precoder)


def test_fixed_precoder_joint_rank_two_layer_power_is_included_once() -> None:
    channel = torch.diag(torch.tensor([4.0, 2.0], dtype=torch.complex128))[None]
    precoder = torch.eye(2, dtype=torch.complex128) / 2**0.5
    sinr = fixed_precoder_sinr([channel], [2], precoder)
    torch.testing.assert_close(sinr, torch.tensor([[8.0, 2.0]], dtype=torch.float64))


def test_receive_basis_rotation_agrees_with_physical_channel_linear_mmse() -> None:
    first = torch.tensor(
        [[[3.0, 0.0], [0.0, 2.0], [0.0, 0.0]], [[2.0, 0.0], [2.0, 0.0], [0.0, 2.0]]],
        dtype=torch.complex128,
    )
    second = torch.tensor(
        [[[0.0, 3.0], [3.0, 0.0], [2.0, 0.0]], [[0.0, 2.0], [2.0, 0.0], [3.0, 0.0]]],
        dtype=torch.complex128,
    )
    precoder = torch.eye(3, dtype=torch.complex128) / 3**0.5
    receive_rotation = torch.tensor([[1.0, 1.0j], [1.0j, 1.0]], dtype=torch.complex128) / 2**0.5
    expected = []
    for channel, layers in ((first, (0, 1)), (second, (2,))):
        physical_channel = receive_rotation @ channel.mH
        projected = physical_channel @ precoder
        streams = []
        for layer in layers:
            desired = projected[..., layer : layer + 1]
            other = projected[..., [index for index in range(3) if index != layer]]
            covariance = other @ other.mH + torch.eye(2, dtype=torch.complex128)
            streams.append((desired.mH @ torch.linalg.solve(covariance, desired)).real[..., 0])
        expected.append(torch.cat(streams, dim=-1))
    sinr = fixed_precoder_sinr([first, second], [2, 1], precoder)
    torch.testing.assert_close(sinr, torch.cat(expected, dim=-1))


@pytest.mark.parametrize("rank", [torch.tensor([1.5]), torch.tensor([True]), torch.tensor([0])])
def test_fractional_boolean_and_zero_reported_ranks_are_rejected(rank: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="positive finite non-boolean integers"):
        csirs_quality(torch.ones(1, 2, 2, 2), rank)


def test_oversized_reported_rank_is_rejected_before_integer_conversion() -> None:
    rank = torch.tensor([1e20])
    with pytest.raises(ValueError, match="exceeds the available"):
        csirs_quality(torch.ones(1, 2, 2, 2), rank)
    with pytest.raises(ValueError, match="exceeds the available"):
        scaled_srs_channel(_beams(), torch.ones(1, 2, 2, 2), torch.ones(1, 2), rank)


def test_csirs_quality_requires_floating_point_sinr() -> None:
    with pytest.raises(ValueError, match="must be floating-point"):
        csirs_quality(torch.ones(1, 2, 2, 2, dtype=torch.int64), torch.tensor([1]))


@pytest.mark.parametrize("granularity", ["per_allocation", "wideband", "invalid"])
def test_empty_channels_still_validate_cqi_coverage(granularity: str) -> None:
    args = (_beams(n_ue=0), torch.empty(0, 2, 2, 2), torch.ones(3), torch.empty(0))
    with pytest.raises(ValueError, match="CQI"):
        scaled_srs_channel(*args, cqi_granularity=granularity)
    if granularity != "invalid":
        channel = scaled_srs_channel(
            args[0], args[1], torch.empty(0, 2), args[3], cqi_granularity=granularity
        )
        assert channel.shape == (0, 2, 2, 2, 2)


def test_wideband_quality_cannot_hide_per_allocation_variation() -> None:
    with pytest.raises(ValueError, match="repeat one value"):
        scaled_srs_channel(
            _beams(),
            torch.ones(1, 2, 2, 2),
            torch.tensor([[2.0, 3.0]]),
            torch.tensor([1]),
            cqi_granularity="wideband",
        )


@pytest.mark.parametrize("bad_value", [float("inf"), float("nan"), -1.0])
def test_invalid_singular_values_are_rejected(bad_value: float) -> None:
    singular_values = torch.ones(1, 2, 2, 2)
    singular_values[0, 0, 0, 0] = bad_value
    with pytest.raises(ValueError, match="singular values must be nonnegative and finite"):
        scaled_srs_channel(_beams(), singular_values, torch.ones(1, 2), torch.tensor([1]))


def test_precoder_must_cover_each_scheduled_member_layer() -> None:
    with pytest.raises(ValueError, match="sum of scheduled ranks"):
        fixed_precoder_sinr(
            [torch.ones(2, 2, 1, dtype=torch.complex128)], [1], torch.eye(2, dtype=torch.complex128)
        )

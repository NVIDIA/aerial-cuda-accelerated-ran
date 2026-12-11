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

"""CSI-RS beam selection compares frequency-averaged received power."""

from __future__ import annotations

import math

import pytest
import torch

from aerial_sls.feedback.csirs import _beam_rank1, _beam_rank2


@pytest.fixture(params=[1, 2], ids=["rank-one", "rank-two"])
def rank(request: pytest.FixtureRequest) -> int:
    return request.param


@pytest.fixture(params=[torch.complex64, torch.complex128], ids=["complex64", "complex128"])
def dtype(request: pytest.FixtureRequest) -> torch.dtype:
    return request.param


def _codebook(rank: int, dtype: torch.dtype) -> torch.Tensor:
    modes = torch.eye(rank, dtype=dtype) / math.sqrt(rank)
    zero = torch.zeros_like(modes)
    candidates = torch.stack((torch.cat((modes, zero)), torch.cat((zero, modes))), dim=-1)
    return candidates[:, 0] if rank == 1 else candidates


def _select(channel: torch.Tensor, codebook: torch.Tensor, rank: int) -> torch.Tensor:
    return _beam_rank1(channel, codebook) if rank == 1 else _beam_rank2(channel, codebook)


def _candidate(codebook: torch.Tensor, index: int, rank: int) -> torch.Tensor:
    return codebook[:, index : index + 1] if rank == 1 else codebook[..., index]


def test_frequency_phase_rotation_preserves_strongest_mean_power_beam(
    rank: int, dtype: torch.dtype
) -> None:
    modes = torch.eye(rank, dtype=dtype)
    channel = torch.stack(
        (torch.cat((2 * modes, modes), dim=-1), torch.cat((-2 * modes, modes), dim=-1))
    )
    channel = channel.unsqueeze(0)
    codebook = _codebook(rank, dtype)
    rotated = channel * torch.tensor([1, -1], dtype=dtype).reshape(1, 2, 1, 1)
    expected = _candidate(codebook, 0, rank).unsqueeze(0)

    torch.testing.assert_close(_select(channel, codebook, rank), expected, rtol=0, atol=0)
    torch.testing.assert_close(_select(rotated, codebook, rank), expected, rtol=0, atol=0)
    selected_power = (channel @ expected.unsqueeze(1)).abs().square().sum(dim=(-2, -1)).mean()
    weak_power = (channel @ _candidate(codebook, 1, rank)).abs().square().sum(dim=(-2, -1)).mean()
    assert selected_power > weak_power


def test_frequency_flat_channel_retains_coherent_search_choice(
    rank: int, dtype: torch.dtype
) -> None:
    modes = torch.eye(rank, dtype=dtype)
    channel = torch.cat((modes, 3 * modes), dim=-1).reshape(1, 1, rank, 2 * rank)
    channel = channel.expand(2, 5, -1, -1)
    codebook = _codebook(rank, dtype)
    expected = _candidate(codebook, 1, rank).expand(2, -1, -1)

    torch.testing.assert_close(_select(channel, codebook, rank), expected, rtol=0, atol=0)


def test_equal_power_tie_selects_first_codebook_candidate(rank: int, dtype: torch.dtype) -> None:
    modes = torch.eye(rank, dtype=dtype)
    channel = torch.cat((modes, modes), dim=-1).reshape(1, 1, rank, 2 * rank)
    channel = channel.expand(1, 3, -1, -1)
    codebook = _codebook(rank, dtype)

    for candidates in (codebook, codebook.flip(-1)):
        expected = _candidate(candidates, 0, rank).unsqueeze(0)
        torch.testing.assert_close(_select(channel, candidates, rank), expected, rtol=0, atol=0)

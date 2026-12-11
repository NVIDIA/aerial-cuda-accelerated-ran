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

import pytest
import torch

from _sim_params import sim_params
from aerial_sls.feedback import srs
from aerial_sls.sim_params import SimParams


@pytest.fixture(scope="module")
def phy_params() -> SimParams:
    return sim_params(num_tiers=0, num_ues_cell=4)


def _diagonal_channels(
    dtype: torch.dtype, allocations: int, samples: int, ports: int, layers: int
) -> torch.Tensor:
    pages = torch.zeros(4, allocations, samples, ports, layers, dtype=dtype)
    amplitudes = torch.tensor([[4.0, 3.0], [4.0, 0.1], [0.0001, 0.00005], [1.0, 1.0]])
    pages[..., 0, 0] = amplitudes[:, 0, None, None]
    pages[..., 1, 1] = amplitudes[:, 1, None, None]
    return pages


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_diagonal_feedback_selects_rank_from_power_split_sinr(
    phy_params: SimParams, dtype: torch.dtype
) -> None:
    p = phy_params
    pages = _diagonal_channels(dtype, p.num_prbgs, p.sched_alloc_size, p.num_tx, p.num_rx)
    h_fd = (
        pages.permute(0, 3, 4, 1, 2)
        .repeat_interleave(12, dim=-1)
        .reshape(4, p.num_tx, p.num_rx, -1)
    )
    report = srs.generate_user_feedback_ul_batched(
        p, torch.zeros(4), h_fd, torch.ones(4, p.num_prbgs), workspace_bytes=1 << 30
    )

    expected_ranks = torch.tensor([2, 1, 1, 1])[:, None].expand(4, p.num_prbgs)
    expected_sinr = torch.tensor([[8.0, 4.5], [16.0, 0.0], [1e-8, 0.0], [1.0, 0.0]])
    assert torch.equal(report.reported_rank, expected_ranks)
    assert report.reported_sinr is not None
    torch.testing.assert_close(
        report.reported_sinr,
        expected_sinr[:, :, None, None].expand_as(report.reported_sinr),
        check_dtype=False,
        rtol=2e-6,
        atol=1e-12,
    )


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("max_rank", [1, 2])
def test_rank_selection_preserves_free_ranks_locks_and_zero_padding(
    phy_params: SimParams, dtype: torch.dtype, max_rank: int
) -> None:
    p = phy_params
    pages = _diagonal_channels(dtype, 2, 3, 3, 2)
    vectors = torch.eye(2, dtype=dtype).expand(4, 2, 3, 2, 2)
    covariance = torch.ones(4, 2)
    locked_rank = torch.tensor([[1, 0], [0, max_rank], [0, max_rank], [0, max_rank]])

    assert p.phy is not None
    selected_rank, selected_sinr = srs._select_srs_rank(
        pages, vectors, covariance, p.phy, p.target_bler_pdsch, locked_rank, max_rank, 3
    )

    if max_rank == 2:
        expected_ranks = torch.tensor([[1, 2], [1, 2], [1, 2], [1, 2]])
        expected_sinr = torch.tensor(
            [
                [[16.0, 0.0, 0.0], [8.0, 4.5, 0.0]],
                [[16.0, 0.0, 0.0], [8.0, 0.005, 0.0]],
                [[1e-8, 0.0, 0.0], [5e-9, 1.25e-9, 0.0]],
                [[1.0, 0.0, 0.0], [0.5, 0.5, 0.0]],
            ]
        )
    else:
        expected_ranks = torch.ones(4, 2, dtype=torch.long)
        expected_sinr = torch.tensor(
            [[16.0, 0.0, 0.0], [16.0, 0.0, 0.0], [1e-8, 0.0, 0.0], [1.0, 0.0, 0.0]]
        )[:, None, :].expand(4, 2, 3)
    assert torch.equal(selected_rank, expected_ranks)
    assert selected_rank.dtype == torch.long
    assert selected_rank.device == pages.device
    torch.testing.assert_close(
        selected_sinr,
        expected_sinr[:, :, None, :].expand(4, 2, 3, 3).to(pages.real.dtype),
        rtol=2e-6,
        atol=1e-12,
    )


def test_rank_selection_keeps_first_rank_when_no_tbs_is_supported(phy_params: SimParams) -> None:
    pages = torch.zeros(2, 2, 3, 3, 2, dtype=torch.complex64)
    vectors = torch.eye(2, dtype=pages.dtype).expand(2, 2, 3, 2, 2)
    assert phy_params.phy is not None
    selected_rank, selected_sinr = srs._select_srs_rank(
        pages, vectors, torch.ones(2, 2), phy_params.phy, phy_params.target_bler_pdsch, None, 2, 2
    )

    assert torch.equal(selected_rank, torch.ones(2, 2, dtype=torch.long))
    assert torch.count_nonzero(selected_sinr) == 0

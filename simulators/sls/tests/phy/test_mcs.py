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

from aerial_sls import RuntimeContext
from aerial_sls.link_adaptation import ILLA
from aerial_sls.phy import default_phy_params


def test_select_mcs_returns_highest_supported_standard_index() -> None:
    bler = torch.tensor([0.2, 0.09, 0.01], dtype=torch.float32)
    assert ILLA.select_mcs(bler, 0.1) == 2
    assert ILLA.select_mcs(torch.ones(3, dtype=torch.float32), 0.1) == -1


def test_select_mcs_batched_matches_scalar_selection() -> None:
    bler = torch.tensor([[0.2, 0.09, 0.01], [0.5, 0.4, 0.3]], dtype=torch.float32)
    expected = torch.tensor([ILLA.select_mcs(row, 0.1) for row in bler], dtype=torch.float32)
    assert torch.equal(ILLA.select_mcs_batched(bler, 0.1), expected)


def test_batched_pooled_sinr_defaults_to_first_allocation_column() -> None:
    phy = default_phy_params(runtime=RuntimeContext(device="cpu"))
    sinr = torch.full((1, 2, 1), 0.375, dtype=torch.float32)

    mcs, tbs = ILLA.batched_pooled_sinr_to_mcs_to_tbs(
        sinr,
        1,
        phy,
        target_bler=0.1,
    )

    assert torch.equal(mcs, torch.tensor([0], dtype=torch.long))
    assert torch.equal(tbs, torch.tensor([528.0], dtype=torch.float32))


def test_batched_pooled_sinr_uses_nonfirst_count_for_eesm_and_tbs() -> None:
    phy = default_phy_params(runtime=RuntimeContext(device="cpu"))
    sinr = torch.tensor(
        [
            [[0.5], [0.5]],
            [[8.0], [8.0]],
        ],
        dtype=torch.float32,
    )

    mcs, tbs = ILLA.batched_pooled_sinr_to_mcs_to_tbs(
        sinr,
        1,
        phy,
        target_bler=0.1,
        num_allocations=8,
    )

    first_width_mcs, _ = ILLA.batched_pooled_sinr_to_mcs_to_tbs(
        sinr,
        1,
        phy,
        target_bler=0.1,
    )

    assert torch.equal(first_width_mcs, torch.tensor([0, 10], dtype=torch.long))
    assert torch.all(mcs != first_width_mcs)
    assert torch.equal(mcs, torch.tensor([1, 9], dtype=torch.long))
    assert torch.equal(tbs, torch.tensor([6792.0, 44040.0], dtype=torch.float32))


@pytest.mark.parametrize("rank", [0, 3])
def test_batched_pooled_sinr_validates_rank_bounds(rank: int) -> None:
    phy = default_phy_params(runtime=RuntimeContext(device="cpu"))
    sinr = torch.ones(1, 2, rank, dtype=torch.float32)

    with pytest.raises(ValueError, match="rank must be in 1..2"):
        ILLA.batched_pooled_sinr_to_mcs_to_tbs(
            sinr,
            rank,
            phy,
            target_bler=0.1,
        )


@pytest.mark.parametrize("num_allocations", [0, 18])
def test_batched_pooled_sinr_validates_allocation_count_bounds(num_allocations: int) -> None:
    """The upper bound tracks the TBS table, which is sized from the allocation count."""
    phy = default_phy_params(runtime=RuntimeContext(device="cpu"))
    sinr = torch.ones(1, 2, 1, dtype=torch.float32)

    with pytest.raises(ValueError, match=r"num_allocations must be in 1\.\.17"):
        ILLA.batched_pooled_sinr_to_mcs_to_tbs(
            sinr,
            1,
            phy,
            target_bler=0.1,
            num_allocations=num_allocations,
        )


def test_batched_pooled_sinr_validates_sinr_shape() -> None:
    phy = default_phy_params(runtime=RuntimeContext(device="cpu"))
    sinr = torch.ones(1, 2, 2, dtype=torch.float32)

    with pytest.raises(ValueError, match=r"sinr_lin must end in \(samples, 1\)"):
        ILLA.batched_pooled_sinr_to_mcs_to_tbs(
            sinr,
            1,
            phy,
            target_bler=0.1,
        )

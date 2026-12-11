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

"""Physical allocation widths preserve the nominal EESM calibration."""

from __future__ import annotations

import pytest
import torch

from aerial_sls import RuntimeContext
from aerial_sls.link_adaptation import ILLA
from aerial_sls.phy import build_phy_params, default_phy_params, eesm_rx, eesm_rx_batched, eesm_tx


@pytest.mark.parametrize("allocation_size, bandwidth", [(16, 272), (8, 48), (4, 24)])
def test_physical_tables_match_nominal_tables_at_group_boundaries(
    allocation_size: int, bandwidth: int
) -> None:
    phy = build_phy_params(
        scheduler_allocation_size_rbs=allocation_size,
        max_rbs_scheduled=bandwidth,
        runtime=RuntimeContext(device="cpu"),
    )
    assert torch.equal(phy.tbs_by_prb_count[..., allocation_size - 1 :: allocation_size], phy.tbs)
    assert torch.equal(
        phy.code_block_count_by_prb_count[..., allocation_size - 1 :: allocation_size],
        phy.code_block_count,
    )


@pytest.mark.parametrize("rank", [1, 2])
def test_aligned_physical_width_preserves_mcs_tbs_and_bler_exactly(rank: int) -> None:
    phy = default_phy_params(runtime=RuntimeContext(device="cpu"))
    sinr = torch.linspace(0.25, 25, 14 * rank, dtype=torch.float32).reshape(2, 7, rank)
    for allocation_count in range(1, 18):
        nominal = ILLA.batched_pooled_sinr_to_mcs_to_tbs(
            sinr, rank, phy, target_bler=0.1, num_allocations=allocation_count
        )
        physical = ILLA.batched_pooled_sinr_to_mcs_to_tbs(
            sinr, rank, phy, target_bler=0.1, num_physical_prbs=16 * allocation_count
        )
        assert all(torch.equal(expected, actual) for expected, actual in zip(nominal, physical))
        assert torch.equal(
            eesm_tx(sinr[0], phy.eesm_tables, allocation_count),
            eesm_tx(sinr[0], phy.eesm_tables, 1, num_physical_prbs=16 * allocation_count),
        )


def test_partial_allocation_quantizes_its_own_tbs() -> None:
    phy = default_phy_params(runtime=RuntimeContext(device="cpu"))
    sinr = torch.full((1, 7, 1), 3.125519, dtype=torch.float32)
    mcs, tbs = ILLA.batched_pooled_sinr_to_mcs_to_tbs(
        sinr, 1, phy, target_bler=0.1, num_physical_prbs=7
    )

    # N_info = 7 * 142 * 4 * 378 / 1024 yields the 1480-bit TS 38.214 table entry.
    assert mcs.item() == 5
    assert tbs.item() == 1480
    assert tbs.item() != phy.tbs[5, 0, 0].item() * 7 / 16


@pytest.mark.parametrize("width", [1, 7, 31, 49, 79, 271])
def test_receiver_and_scheduler_agree_for_partial_allocation(width: int) -> None:
    phy = default_phy_params(runtime=RuntimeContext(device="cpu"))
    sinr = torch.linspace(0.5, 20, width * 2, dtype=torch.float32).reshape(width, 2)
    tx = eesm_tx(sinr, phy.eesm_tables, 1, num_physical_prbs=width)

    for mcs in (0, 5, 13, 27):
        rx = eesm_rx(sinr, phy.eesm_tables, 1, mcs, 1, num_physical_prbs=width)
        torch.testing.assert_close(rx, tx[mcs])


def test_batched_receiver_preserves_each_process_physical_width() -> None:
    phy = default_phy_params(runtime=RuntimeContext(device="cpu"))
    widths = torch.tensor([7, 79, 271])
    streams = torch.tensor([1, 2, 1])
    mcs = torch.tensor([6, 14, 21])
    profiles = [
        torch.full((int(w), int(r)), 8.0, dtype=torch.float32) for w, r in zip(widths, streams)
    ]
    padded = torch.nn.utils.rnn.pad_sequence([s.flatten() for s in profiles], batch_first=True)

    actual = eesm_rx_batched(
        padded,
        torch.tensor([s.numel() for s in profiles]),
        phy.eesm_tables,
        num_streams=streams,
        mcs=mcs,
        num_allocations=torch.ones(3, dtype=torch.long),
        num_physical_prbs=widths,
    )
    expected = torch.stack(
        [
            eesm_rx(s, phy.eesm_tables, 1, int(m), 1, num_physical_prbs=int(w))
            for s, m, w in zip(profiles, mcs, widths)
        ]
    )
    assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    "width, error", [(0, ValueError), (273, ValueError), (1.5, TypeError), (True, TypeError)]
)
def test_physical_width_rejects_invalid_counts(
    width: int | float | bool, error: type[Exception]
) -> None:
    with pytest.raises(error, match="num_physical_prbs"):
        ILLA.batched_pooled_sinr_to_mcs_to_tbs(
            torch.ones(1, 1, 1, dtype=torch.float32),
            1,
            default_phy_params(runtime=RuntimeContext(device="cpu")),
            target_bler=0.1,
            num_physical_prbs=width,  # ty: ignore[invalid-argument-type]  # Exercise invalid count validation.
        )

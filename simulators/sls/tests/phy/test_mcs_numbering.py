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

"""Standard MCS indices must not overlap the no-transmission sentinel."""

from __future__ import annotations

from typing import Literal

import pytest
import torch

from _sim_params import sim_params
from aerial_sls import RuntimeContext
from aerial_sls.harq.ir import HarqIr
from aerial_sls.harq.transmission import record_transmission
from aerial_sls.link_adaptation import ILLA
from aerial_sls.phy import build_phy_params, eesm_rx, eesm_tx
from aerial_sls.phy.eesm import eesm_rx_batched
from aerial_sls.scheduler.metadata import SchedulerDecisionHistory
from aerial_sls.state import init_link_state


def test_illa_distinguishes_mcs_zero_from_no_selection() -> None:
    bler = torch.ones(3, 28, dtype=torch.float32)
    bler[1, 0] = 0.01
    bler[2, 27] = 0.01

    assert [ILLA.select_mcs(row, 0.1) for row in bler] == [-1, 0, 27]
    assert torch.equal(ILLA.select_mcs_batched(bler, 0.1), torch.tensor([-1, 0, 27]))


def test_receiver_uses_standard_mcs_indices() -> None:
    phy = build_phy_params(runtime=RuntimeContext(device="cpu"))
    sinr = torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.float32)
    tx = eesm_tx(sinr, phy.eesm_tables, 1)
    for mcs in (0, 27):
        assert torch.equal(eesm_rx(sinr, phy.eesm_tables, 1, mcs, 1), tx[mcs])
        batched = eesm_rx_batched(
            sinr.reshape(1, -1),
            torch.tensor([sinr.numel()]),
            phy.eesm_tables,
            num_streams=torch.tensor([1]),
            mcs=torch.tensor([mcs]),
            num_allocations=torch.tensor([1]),
        )
        assert torch.equal(batched[0], tx[mcs])


@pytest.mark.parametrize("mcs", [-1, 28])
def test_receiver_rejects_missing_or_reserved_mcs_before_indexing(mcs: int) -> None:
    phy = build_phy_params(runtime=RuntimeContext(device="cpu"))
    sinr = torch.ones(2, 1, dtype=torch.float32)
    with pytest.raises(ValueError, match="mcs"):
        eesm_rx(sinr, phy.eesm_tables, 1, mcs, 1)
    with pytest.raises(ValueError, match="mcs"):
        eesm_rx_batched(
            sinr.reshape(1, -1),
            torch.tensor([2]),
            phy.eesm_tables,
            num_streams=torch.tensor([1]),
            mcs=torch.tensor([mcs]),
            num_allocations=torch.tensor([1]),
        )


@pytest.mark.parametrize("direction", ["dl", "ul"])
def test_schedule_and_harq_reset_to_no_mcs_not_mcs_zero(direction: Literal["dl", "ul"]) -> None:
    params = sim_params(num_tiers=0, num_ues_cell=1, harq_mode="ir")
    link = init_link_state(params, direction)
    assert (link.schedule.mcs == -1).all()
    assert (link.harq.mcs == -1).all()
    link.schedule.mcs[0].fill_(0)
    link.schedule.clear_cell(0)
    assert (link.schedule.mcs == -1).all()
    record_transmission(link.harq, 0, 0, slot=0, rank=1, mcs=0, coded_tbs=24, payload_bits=24)
    assert link.harq.mcs[0, 0] == 0
    link.harq.release_process(0, 0)
    assert link.harq.mcs[0, 0] == -1


def test_unrecorded_scheduler_metadata_has_no_mcs() -> None:
    history = SchedulerDecisionHistory.allocate(1, 1, 2, 3)
    assert history.mcs.dtype == torch.int16
    assert (history.mcs == -1).all()


def test_link_adaptation_returns_no_rate_without_indexing_last_mcs() -> None:
    phy = build_phy_params(runtime=RuntimeContext(device="cpu"))
    mcs, tbs = ILLA.batched_pooled_sinr_to_mcs_to_tbs(
        torch.full((1, 4, 1), 1e-12, dtype=torch.float32), 1, phy, target_bler=0.1
    )
    assert mcs.item() == -1
    assert tbs.item() == 0


@pytest.mark.parametrize("mcs", [-1, 28])
@pytest.mark.parametrize("retransmission", [False, True])
def test_ir_rejects_missing_or_reserved_mcs(mcs: int, retransmission: bool) -> None:
    params = sim_params(num_tiers=0, num_ues_cell=1, build_phy=True, harq_mode="ir")
    sinr = torch.ones(2, 1, dtype=torch.float32)
    assert params.phy is not None
    with pytest.raises(ValueError, match="mcs"):
        HarqIr(params.harq).combine(
            sinr,
            sinr,
            mcs_ue=mcs,
            n_attempts=1,
            mcs_table=params.phy.mcs_table,
            harq_retr=retransmission,
        )


def test_ir_keeps_lowest_standard_mcs_at_reduced_rate() -> None:
    params = sim_params(num_tiers=0, num_ues_cell=1, build_phy=True, harq_mode="ir")
    sinr = torch.ones(2, 1, dtype=torch.float32)
    assert params.phy is not None
    combined, mcs, attempts = HarqIr(params.harq).combine(
        sinr, sinr, mcs_ue=0, n_attempts=1, mcs_table=params.phy.mcs_table, harq_retr=True
    )
    assert mcs == 0
    assert attempts == 2
    assert torch.equal(combined, torch.cat([sinr, sinr], dim=1))

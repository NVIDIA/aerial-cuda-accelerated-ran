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

"""Unit tests for HARQ PHY combining (Chase vs IR)."""

from __future__ import annotations

import pytest
import torch

from _sim_params import sim_params
from aerial_sls.harq import NoHarq, harq_model_from_params
from aerial_sls.harq.chase import ChaseHarq
from aerial_sls.harq.ir import HarqIr
from aerial_sls.sim_params import SimParams

REAL = torch.float32


def _mcs_table(p: SimParams) -> torch.Tensor:
    assert p.phy is not None
    return p.phy.mcs_table


@pytest.mark.parametrize(("n_attempts", "expected_mcs"), [(1, 3), (2, 2)])
def test_combine_ir_concatenates_columns(n_attempts: int, expected_mcs: int) -> None:
    p = sim_params(
        num_tiers=0,
        num_ues_cell=2,
        build_phy=True,
        build_codebook=False,
        harq_mode="ir",
    )
    current = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=REAL)
    stored = torch.tensor([[5.0, 6.0], [7.0, 8.0]], dtype=REAL)
    sinr_f, mcs_eff, n_rx_tx = HarqIr(p.harq).combine(
        current,
        stored,
        mcs_ue=7,
        n_attempts=n_attempts,
        mcs_table=_mcs_table(p),
        harq_retr=True,
    )
    assert torch.equal(sinr_f, torch.cat([current, stored], dim=1))
    assert mcs_eff == expected_mcs
    assert n_rx_tx == n_attempts + 1


def test_combine_chase_sums_and_keeps_mcs() -> None:
    p = sim_params(
        num_tiers=0,
        num_ues_cell=2,
        build_phy=True,
        build_codebook=False,
        harq_mode="chase",
    )
    current = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=REAL)
    stored = torch.tensor([[5.0, 6.0], [7.0, 8.0]], dtype=REAL)
    sinr_f, mcs_eff, n_rx_tx = ChaseHarq(p.harq).combine(
        current,
        stored,
        mcs_ue=8,
        n_attempts=1,
        mcs_table=_mcs_table(p),
        harq_retr=True,
    )
    assert torch.allclose(sinr_f, current + stored)
    assert mcs_eff == 8
    assert n_rx_tx == 1


def test_harq_model_factory() -> None:
    off = sim_params(num_tiers=0, num_ues_cell=2, build_phy=False, build_codebook=False)
    assert isinstance(harq_model_from_params(off.harq), NoHarq)

    ir = sim_params(
        num_tiers=0,
        num_ues_cell=2,
        build_phy=False,
        build_codebook=False,
        harq_mode="ir",
    )
    assert isinstance(harq_model_from_params(ir.harq), HarqIr)

    cc = sim_params(
        num_tiers=0,
        num_ues_cell=2,
        build_phy=False,
        build_codebook=False,
        harq_mode="chase",
    )
    assert isinstance(harq_model_from_params(cc.harq), ChaseHarq)


def test_chase_combine_shape_mismatch_raises() -> None:
    p = sim_params(num_tiers=0, num_ues_cell=2, build_phy=True, build_codebook=False)
    current = torch.ones(2, 2, dtype=REAL)
    stored = torch.ones(2, 1, dtype=REAL)
    with pytest.raises(ValueError, match="matching SINR shapes"):
        ChaseHarq(p.harq).combine(
            current,
            stored,
            mcs_ue=8,
            n_attempts=1,
            mcs_table=_mcs_table(p),
            harq_retr=True,
        )


@pytest.mark.parametrize("model_type", [ChaseHarq, HarqIr])
def test_retransmission_requires_stored_sinr(model_type: type[ChaseHarq] | type[HarqIr]) -> None:
    p = sim_params(num_tiers=0, num_ues_cell=2, build_phy=True, build_codebook=False)
    with pytest.raises(ValueError, match="missing stored SINR"):
        model_type(p.harq).combine(
            torch.ones(2, 1, dtype=REAL),
            None,
            mcs_ue=8,
            n_attempts=1,
            mcs_table=_mcs_table(p),
            harq_retr=True,
        )

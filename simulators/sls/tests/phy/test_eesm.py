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

"""Offline self-consistency tests for the Nvidia EESM PHY abstraction."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from aerial_sls import RuntimeContext
from aerial_sls.harq.chase import ChaseHarq
from aerial_sls.harq.ir import HarqIr
from aerial_sls.harq.params import HarqParams
from aerial_sls.phy import (
    build_phy_params,
    default_phy_params,
    eesm_rx,
    eesm_tx,
)
from aerial_sls.phy import eesm as eesm_module
from aerial_sls.phy.awgn_curves import reconstruct_raw_curve
from aerial_sls.phy.eesm import _bler_from_curves_batched
from aerial_sls.phy.table_loader import AwgnCurveKey, load_phy_abstraction_bundle


def test_tx_shape_and_range() -> None:
    p = default_phy_params(runtime=RuntimeContext(device="cpu"))
    sinr = torch.tensor([0.5, 1.0, 2.0, 4.0], dtype=torch.float32).reshape(-1, 1)
    bler = eesm_tx(sinr, p.eesm_tables, num_allocations=5)
    assert tuple(bler.shape) == (28,)
    assert torch.all(bler >= 0) and torch.all(bler <= 1)


def test_tx_monotonic_in_sinr() -> None:
    """Higher (constant) SINR must not increase BLER for any MCS."""
    p = default_phy_params(runtime=RuntimeContext(device="cpu"))
    lo = eesm_tx(torch.full((6, 1), 2.0, dtype=torch.float32), p.eesm_tables, 5)
    hi = eesm_tx(torch.full((6, 1), 50.0, dtype=torch.float32), p.eesm_tables, 5)
    assert torch.all(hi <= lo + 1e-12)


def test_rx_equals_tx_for_single_mcs() -> None:
    """nRxTx=1, single stream → rx-side equals the tx-side entry for that MCS."""
    p = default_phy_params(runtime=RuntimeContext(device="cpu"))
    sinr = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float32).reshape(-1, 1)
    tx = eesm_tx(sinr, p.eesm_tables, num_allocations=7)
    for mcs in (0, 5, 13, 20, 27):
        rx = eesm_rx(sinr, p.eesm_tables, n_rx_tx=1, mcs=mcs, num_allocations=7)
        assert torch.allclose(rx, tx[mcs], atol=1e-12)


def test_batched_rx_matches_heterogeneous_scalar_calls() -> None:
    tables = default_phy_params(runtime=RuntimeContext(device="cpu"))
    sinrs = [
        torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.float32),
        torch.tensor([[0.5, 1.5], [2.5, 3.5]], dtype=torch.float32),
        torch.tensor([[4.0], [5.0]], dtype=torch.float32),
    ]
    padded = torch.nn.utils.rnn.pad_sequence([sinr.reshape(-1) for sinr in sinrs], batch_first=True)
    lengths = torch.tensor([sinr.numel() for sinr in sinrs])
    streams = torch.tensor([1, 2, 1])
    mcs = torch.tensor([3, 10, 21])
    num_allocations = torch.tensor([2, 4, 1])

    actual = eesm_module.eesm_rx_batched(
        padded,
        lengths,
        tables.eesm_tables,
        num_streams=streams,
        mcs=mcs,
        num_allocations=num_allocations,
    )
    expected = torch.stack(
        [
            eesm_rx(sinrs[0], tables.eesm_tables, n_rx_tx=1, mcs=3, num_allocations=2),
            eesm_rx(sinrs[1], tables.eesm_tables, n_rx_tx=1, mcs=10, num_allocations=4),
            eesm_rx(sinrs[2], tables.eesm_tables, n_rx_tx=1, mcs=21, num_allocations=1),
        ]
    )

    assert torch.equal(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_grouped_tx_matches_scalar_for_unequal_histories(dtype: torch.dtype) -> None:
    tables = default_phy_params(runtime=RuntimeContext(device="cpu", dtype=dtype)).eesm_tables
    groups = [
        (torch.tensor([[0.1], [30.0]], dtype=dtype), 1, 1),
        (torch.linspace(0.5, 40.0, 12, dtype=dtype).reshape(3, 4), 2, 2),
        (torch.linspace(0.2, 25.0, 21, dtype=dtype).reshape(3, 7), 1, 7),
        (torch.linspace(2.0, 30.0, 68, dtype=dtype).reshape(2, 34), 2, 17),
    ]

    actual = eesm_module.eesm_bler_grouped(groups, tables)
    expected = torch.stack(
        [
            eesm_tx(row.reshape(-1, rank), tables, count)
            for samples, rank, count in groups
            for row in samples
        ]
    )

    # Different batch shapes can select floating-point kernels with different rounding.
    torch.testing.assert_close(actual, expected, rtol=4 * torch.finfo(dtype).eps, atol=0)
    assert torch.equal(actual < 0.1, expected < 0.1)


def test_cuphy_uses_reconstructed_code_bler_and_composes_transport_bler() -> None:
    phy = build_phy_params(max_rbs_scheduled=115, runtime=RuntimeContext(device="cpu"))
    key = AwgnCurveKey(2, 0, 1, 2, 1960)
    raw = next(
        curve
        for curve in load_phy_abstraction_bundle().curves
        if curve.supported and curve.key == key
    )
    code_bler = reconstruct_raw_curve(raw)[0]
    sinr_linear = 10 ** (raw.snr_db[0] / 10)

    actual = eesm_rx(
        torch.full((8, 1), sinr_linear, dtype=torch.float32),
        phy.eesm_tables,
        n_rx_tx=1,
        mcs=0,
        num_allocations=1,
        num_physical_prbs=115,
    )

    assert actual == torch.tensor(1 - (1 - code_bler) ** 2, dtype=torch.float32)


def test_cuphy_below_measured_support_is_conservative_failure() -> None:
    phy = build_phy_params(max_rbs_scheduled=1, runtime=RuntimeContext(device="cpu"))

    actual = eesm_rx(
        torch.full((8, 1), 1e-12, dtype=torch.float32),
        phy.eesm_tables,
        n_rx_tx=1,
        mcs=0,
        num_allocations=1,
        num_physical_prbs=1,
    )

    assert actual == 1


def test_cuphy_supports_the_existing_harq_ir_effective_mcs_equation() -> None:
    phy = build_phy_params(max_rbs_scheduled=16, runtime=RuntimeContext(device="cpu"))
    current = torch.full((8, 1), 3.0, dtype=torch.float32)
    stored = torch.full((8, 1), 2.0, dtype=torch.float32)
    combined, effective_mcs, n_rx_tx = HarqIr(HarqParams(mode="ir")).combine(
        current,
        stored,
        mcs_ue=7,
        n_attempts=1,
        mcs_table=phy.mcs_table,
        harq_retr=True,
    )

    bler = eesm_rx(
        combined,
        phy.eesm_tables,
        n_rx_tx=n_rx_tx,
        mcs=effective_mcs,
        num_allocations=1,
        num_physical_prbs=16,
    )

    curve_index = int(phy.curve_index_by_prb_count[effective_mcs, 0, 15])
    assert effective_mcs == 3
    assert n_rx_tx == 2
    assert combined.shape == (8, 2)
    assert phy.curve_keys[curve_index] == AwgnCurveKey(2, 3, 1, 2, 2040)
    assert 0 <= bler <= 1


def test_cuphy_chase_combining_keeps_mcs_and_uses_the_same_curve_family() -> None:
    phy = build_phy_params(max_rbs_scheduled=16, runtime=RuntimeContext(device="cpu"))
    current = torch.full((8, 1), 3.0, dtype=torch.float32)
    stored = torch.full((8, 1), 2.0, dtype=torch.float32)
    combined, effective_mcs, n_rx_tx = ChaseHarq(HarqParams(mode="chase")).combine(
        current,
        stored,
        mcs_ue=7,
        n_attempts=1,
        mcs_table=phy.mcs_table,
        harq_retr=True,
    )

    curve_index = int(phy.curve_index_by_prb_count[effective_mcs, 0, 15])
    bler = eesm_rx(
        combined,
        phy.eesm_tables,
        n_rx_tx=n_rx_tx,
        mcs=effective_mcs,
        num_allocations=1,
        num_physical_prbs=16,
    )

    assert effective_mcs == 7
    assert n_rx_tx == 1
    assert torch.equal(combined, current + stored)
    assert phy.curve_keys[curve_index] == AwgnCurveKey(2, 7, 1, 1, 4376)
    assert 0 <= bler <= 1


def test_tx_extremes_use_conservative_failure_and_composed_high_snr_endpoints() -> None:
    p = build_phy_params(runtime=RuntimeContext(device="cpu"))
    huge = eesm_tx(torch.full((4, 1), 1e6, dtype=torch.float32), p.eesm_tables, 17)
    tiny = eesm_tx(torch.full((4, 1), 1e-6, dtype=torch.float32), p.eesm_tables, 17)
    indices = p.curve_index_by_prb_count[:, 0, 271]
    endpoints = p.bler_sinr_y[indices, p.bler_sinr_len[indices] - 1]
    counts = p.code_block_count_by_prb_count[:, 0, 271]
    expected = 1 - (1 - endpoints.to(torch.float64)) ** counts

    torch.testing.assert_close(huge, expected.to(torch.float32), atol=1e-6, rtol=1e-5)
    assert torch.equal(tiny, torch.ones_like(tiny))
    assert bool((huge > 0).all())


def test_runtime_interpolation_uses_logit_space_and_conservative_boundaries() -> None:
    tables = replace(
        build_phy_params(runtime=RuntimeContext(device="cpu")).eesm_tables,
        bler_sinr_x=torch.tensor([[0.0, 2.0]], dtype=torch.float32),
        bler_sinr_y=torch.tensor([[0.8, 0.1]], dtype=torch.float32),
        bler_sinr_len=torch.tensor([2]),
    )

    actual = _bler_from_curves_batched(
        tables,
        torch.tensor([-1.0, 0.0, 1.0, 2.0, 3.0], dtype=torch.float32),
        torch.zeros(5, dtype=torch.long),
    )

    torch.testing.assert_close(actual, torch.tensor([1.0, 0.8, 0.4, 0.1, 0.1], dtype=torch.float32))

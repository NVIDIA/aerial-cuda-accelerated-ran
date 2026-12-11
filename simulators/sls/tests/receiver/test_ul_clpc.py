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

"""UL closed-loop power control (``pc_mode == 2``) offline coverage.

This module guards the control law and pins that ``receiver_cell_ul`` feeds CLPC
a **linear** post-SINR tensor rather than a dB one.
"""

from __future__ import annotations

import math
import types
from typing import Any, cast

import pytest
import torch

from _sim_params import sim_params
from aerial_sls.feedback.srs import generate_user_feedback_ul
from aerial_sls.receiver.ul_receive import (
    CLPC_RX_SINR_CEILING_DB,
    _ul_apply_clpc,
    receiver_cell_ul,
)
from aerial_sls.sim_params import SimParams
from aerial_sls.state import init_link_state

COMPLEX = torch.complex64
REAL = torch.float32

TARGET = 5.0
MAX_POWER = 23.0
TX_IN = 10.0


def _p(*, pc_mode: int = 2, target: float = TARGET, max_power: float = MAX_POWER) -> SimParams:
    return cast(
        SimParams,
        types.SimpleNamespace(pc_mode=pc_mode, target_sinr=target, max_power_ul=max_power),
    )


def _run(sinr_db: list[float | None], *, tx_in: float = TX_IN, **kw: Any) -> float:
    """Apply CLPC to one UE whose per-allocation SINRs are given in dB (None = absent)."""
    post = torch.full((len(sinr_db), 1), float("nan"), dtype=REAL)
    for a, val in enumerate(sinr_db):
        if val is not None:
            post[a, 0] = 10.0 ** (0.1 * val)
    tx = torch.tensor([tx_in], dtype=REAL)
    _ul_apply_clpc(_p(**kw), post, tx, [0])
    return float(tx[0])


# (rx SINR [dB] applied to every allocation, expected delta)
#
# Power decreases only above both the target SINR and 30 dB, an absolute
# ceiling — so everything between the target and 30 dB holds.
@pytest.mark.parametrize(
    "sinr_db,expected_delta",
    [
        (-20.0, +1.0),
        (-3.0, +1.0),
        (4.9, +1.0),
        (5.0, 0.0),  # exactly at target: neither branch fires
        (6.0, 0.0),
        (8.0, 0.0),  # the old ``target_sinr + 3`` gate decremented from here up
        (10.0, 0.0),
        (20.0, 0.0),
        (29.9, 0.0),
        (30.0, 0.0),  # ``> 30``, not ``>= 30``
        (30.1, -1.0),
        (50.0, -1.0),
    ],
)
def test_clpc_control_law(sinr_db: float, expected_delta: float) -> None:
    assert _run([sinr_db, sinr_db]) == pytest.approx(TX_IN + expected_delta, rel=1e-12, abs=0.0)


def test_clpc_ceiling_is_absolute() -> None:
    """With a target above the ceiling, the first branch wins and the UE steps up."""
    above = CLPC_RX_SINR_CEILING_DB + 0.5
    assert _run([above, above]) == TX_IN - 1.0
    assert _run([above, above], target=CLPC_RX_SINR_CEILING_DB + 10.0) == TX_IN + 1.0


def test_clpc_clamps_up_step_at_max_power() -> None:
    assert _run([-3.0, -3.0], tx_in=MAX_POWER) == pytest.approx(MAX_POWER, rel=1e-12, abs=0.0)


def test_clpc_clamps_a_ue_already_above_max_power() -> None:
    """``:252`` runs ``min(maxPowerUL, ...)`` on every branch, including delta 0."""
    assert _run([20.0, 20.0], tx_in=MAX_POWER + 5.0) == pytest.approx(MAX_POWER, rel=1e-12)
    assert _run([40.0, 40.0], tx_in=MAX_POWER + 5.0) == pytest.approx(MAX_POWER, rel=1e-12)
    assert _run([-3.0, -3.0], tx_in=MAX_POWER + 5.0) == pytest.approx(MAX_POWER, rel=1e-12)


def test_clpc_skips_unscheduled_ue() -> None:
    """No valid allocation -> no assignment at all, so not even the clamp applies."""
    assert _run([None, None], tx_in=MAX_POWER + 5.0) == MAX_POWER + 5.0


def test_clpc_ignores_absent_allocations_in_the_mean() -> None:
    """One allocation at +6.02 dB holds; averaging the sentinel in would step up."""
    assert _run([None, 6.0206], tx_in=TX_IN) == pytest.approx(TX_IN, rel=1e-12, abs=0.0)


def test_clpc_averages_linear_not_db() -> None:
    """``10*log10(mean(lin))``, not ``mean(10*log10(lin))`` — they pick different branches."""
    lin = [1e-3, 1e1]
    lin_mean_db = 10.0 * math.log10(sum(lin) / len(lin))
    db_mean = sum(10.0 * math.log10(v) for v in lin) / len(lin)
    assert lin_mean_db > TARGET > db_mean, "case no longer separates the two domains"

    post = torch.tensor([[lin[0]], [lin[1]]], dtype=REAL)
    tx = torch.tensor([TX_IN], dtype=REAL)
    _ul_apply_clpc(_p(), post, tx, [0])
    assert float(tx[0]) == pytest.approx(TX_IN, rel=1e-12, abs=0.0), "dB-mean would step up"


def test_clpc_is_a_noop_unless_pc_mode_is_2() -> None:
    for pc_mode in (0, 1, 3):
        assert _run([-20.0, -20.0], pc_mode=pc_mode) == TX_IN


def test_clpc_open_loop_default_leaves_power_alone() -> None:
    """The shipped default is ``pc_mode = 1``, so CLPC must not fire under it."""
    p = sim_params(num_tiers=0, num_ues_cell=3, simulation_mode=2)
    assert p.pc_mode == 1
    post = torch.full((p.num_prbgs, p.num_ues), 1e-6, dtype=REAL)
    tx = torch.full((p.num_ues,), TX_IN, dtype=REAL)
    _ul_apply_clpc(p, post, tx, list(range(p.num_ues)))
    assert torch.equal(tx, torch.full((p.num_ues,), TX_IN, dtype=REAL))


# --------------------------------------------------------------------------- #
# wiring: receiver_cell_ul must hand CLPC a LINEAR tensor
# --------------------------------------------------------------------------- #
def _receive(pc_mode: int) -> tuple[SimParams, torch.Tensor, torch.Tensor]:
    """Run one cell through ``receiver_cell_ul`` with a synthetic non-zero channel.

    The receiver is driven directly so the test controls a non-zero channel;
    an all-zero channel would leave ``post_sinr_lin`` degenerate.
    """
    p = sim_params(num_tiers=0, num_ues_cell=3, simulation_mode=2)
    p.pc_mode = pc_mode
    p.target_sinr = TARGET
    ul = init_link_state(p, "ul")
    num_sc = p.num_prbgs * p.sched_alloc_size * 12

    g = torch.Generator().manual_seed(7)
    H = torch.complex(
        torch.randn(p.num_tx, p.num_rx, num_sc, generator=g, dtype=REAL),
        torch.randn(p.num_tx, p.num_rx, num_sc, generator=g, dtype=REAL),
    )
    r_cov = torch.full((p.num_prbgs,), p.noise_floor_sc_ul, dtype=REAL)
    report = generate_user_feedback_ul(p, range_loss=80.0, H_fd=H, r_cov=r_cov, serving_cell=0)

    ul.schedule.served_ues[0, 0, 0] = 0
    ri = max(int(report.reported_rank[0].item()), 1)
    ul.schedule.rank[0, 0, 0, 0] = ri
    ul.schedule.mcs[0, 0, 0, 0] = 10
    ul.schedule.tbs[0, 0, 0, 0] = 1000.0
    assert report.singular_vectors is not None
    ul.tx_precoder[0, :, :ri, :, 0, 0] = report.singular_vectors[:, :ri, :, 0]

    H_mat = torch.complex(
        torch.randn(p.num_tx, p.num_rx, num_sc, 1, generator=g, dtype=REAL),
        torch.randn(p.num_tx, p.num_rx, num_sc, 1, generator=g, dtype=REAL),
    )
    tx_powers = torch.full((p.num_ues,), TX_IN, dtype=REAL)
    _, tx_out, _, post = receiver_cell_ul(
        p,
        ul,
        slot=0,
        user_tbs=torch.zeros(p.num_ues, dtype=REAL),
        serving_cell=0,
        range_loss_ul=torch.full((p.num_cells, p.num_ues), 80.0, dtype=REAL),
        H_mat=H_mat,
        ues_cell=[0],
        R_cov_cell=torch.zeros(p.num_tx, p.num_tx, num_sc, dtype=COMPLEX),
        tx_powers=tx_powers,
        generator=torch.Generator().manual_seed(3),
    )
    return p, tx_out, post


def test_receiver_returns_linear_post_sinr() -> None:
    """The returned tensor is a linear SINR: strictly positive, NaN where unscheduled."""
    p, _, post = _receive(pc_mode=1)
    assert post.shape == (p.num_prbgs, p.num_ues)
    assert post.dtype == REAL
    assert float(post[0, 0]) > 0.0
    # Only allocation 0 of UE 0 was scheduled; everything else stays absent.
    mask = torch.ones_like(post, dtype=torch.bool)
    mask[0, 0] = False
    assert post[mask].isnan().all()


def test_receiver_clpc_consumes_the_linear_tensor() -> None:
    """The step ``receiver_cell_ul`` takes is the one the linear mean implies."""
    p, tx_off, post = _receive(pc_mode=1)
    assert torch.equal(tx_off, torch.full((p.num_ues,), TX_IN, dtype=REAL))

    _, tx_on, post_on = _receive(pc_mode=2)
    assert torch.equal(post.isnan(), post_on.isnan())

    valid = post_on[:, 0][~post_on[:, 0].isnan()]
    rx_sinr_db = 10.0 * math.log10(float(valid.mean()))
    if rx_sinr_db < TARGET:
        expected = TX_IN + 1.0
    elif rx_sinr_db > CLPC_RX_SINR_CEILING_DB:
        expected = TX_IN - 1.0
    else:
        expected = TX_IN
    assert float(tx_on[0]) == pytest.approx(min(p.max_power_ul, expected), rel=1e-12, abs=0.0)
    # Untouched UEs keep their power (only ues_cell=[0] was handed to the receiver).
    assert float(tx_on[1]) == TX_IN

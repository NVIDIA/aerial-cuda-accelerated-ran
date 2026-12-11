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

"""Behavioral precision contracts for nonzero uplink feedback and reception."""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch

from _sim_params import sim_params
from aerial_sls import Channel, Csi, Harq, Phy, Scene, Scheduler, Traffic
from aerial_sls.api._params_builder import build_params
from aerial_sls.feedback.process import SchedulerReport
from aerial_sls.feedback.srs import generate_user_feedback_ul, generate_user_feedback_ul_batched
from aerial_sls.receiver.ul_interference import cov_matrix_other_cell_ul
from aerial_sls.receiver.ul_receive import _ul_fb_cov, receiver_cell_ul
from aerial_sls.runtime import RuntimeContext
from aerial_sls.scheduler.ul_greedy import schedule_greedy_ul
from aerial_sls.sim_params import SimParams
from aerial_sls.state import init_link_state

REAL = torch.float32


def test_fresh_process_single_precision_defaults_compute_an_awgn_sinr() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import torch
from aerial_sls import RuntimeContext
runtime = RuntimeContext(device="cpu")
REAL, COMPLEX = runtime.real_dtype, runtime.complex_dtype
from aerial_sls.receiver.mmse import mmse_irc
assert REAL == torch.float32 and COMPLEX == torch.complex64
h = torch.tensor([[[2.0]]], dtype=COMPLEX)
r = torch.tensor([[[4.0]]], dtype=COMPLEX)
out = mmse_irc(h, r)
assert out.dtype == REAL
torch.testing.assert_close(out, torch.ones(1, 1, dtype=REAL))
""",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("real", "complex_dtype"), [(torch.float32, torch.complex64), (torch.float64, torch.complex128)]
)
def test_ul_feedback_schedule_and_nonzero_reception_follow_configured_precision(
    real: torch.dtype, complex_dtype: torch.dtype
) -> None:
    p = build_params(
        scene=Scene(num_tiers=0, num_ues_cell=1, bs_ant=(1, 1), bs_subarray=(1, 1), ue_ant=(1, 1)),
        channel=Channel(),
        csi=Csi(type="srs", max_rank=2),
        harq=Harq(),
        scheduler=Scheduler(),
        traffic=Traffic(),
        phy=Phy(),
        duplex="FDD",
        direction="ul",
        runtime=RuntimeContext(device="cpu", dtype=real),
    )
    p.noise_floor_sc_ul = 0.5
    link = init_link_state(p, "ul")
    samples = p.num_prbgs * p.sched_alloc_size * 12
    channel = torch.zeros(p.num_ues, 2, 2, samples, dtype=complex_dtype)
    channel[:, 0, 0] = 3.0
    channel[:, 1, 1] = 1.5
    losses = torch.zeros(p.num_ues, dtype=real)
    covariance = torch.full((p.num_ues, p.num_prbgs), 0.5, dtype=real)
    batched = generate_user_feedback_ul_batched(p, losses, channel, covariance)
    scalar = generate_user_feedback_ul(p, 0.0, channel[0], covariance[0], 0)
    for report in (scalar, batched):
        for field in ("channel_estimate", "singular_vectors", "singular_channel"):
            value = getattr(report, field)
            assert value.dtype == complex_dtype
            assert value.device.type == "cpu"
        for field in ("reported_sinr", "singular_values"):
            value = getattr(report, field)
            assert value.dtype == real
            assert value.device.type == "cpu"
    assert (scalar.reported_rank.dtype, batched.reported_rank.dtype) == (real, torch.long)
    expected_values = torch.tensor([3.0, 1.5], dtype=real)[:, None, None].expand(
        2, p.sched_alloc_size, p.num_prbgs
    )
    torch.testing.assert_close(scalar.singular_values, expected_values)
    assert batched.singular_values is not None
    torch.testing.assert_close(batched.singular_values[0], expected_values)
    serving = torch.arange(p.num_ues)
    powers = torch.zeros(p.num_ues, dtype=real)
    schedule_greedy_ul(
        p,
        link,
        serving,
        cell=0,
        num_valid_slots=0,
        tx_powers=powers,
        r_cov_ul=0.5,
        csi_report=SchedulerReport.from_report(batched, direction="ul"),
    )
    assert bool((link.schedule.served_ues[0, 0] == 0).all())
    assert bool((link.schedule.tbs[0, 0, 0] > 0).all())
    assert link.tx_precoder.dtype == complex_dtype
    assert link.schedule.tbs.dtype == real
    link.schedule.served_ues[1, 0, 0] = 1
    weak = torch.zeros(p.num_cells, p.num_ues, dtype=real)
    weak[0, 1] = 0.25
    interference = cov_matrix_other_cell_ul(
        p,
        link,
        cir_accel=None,
        r_cov_ul_weak=weak,
        serving_cell_ssp=serving,
        t_slot=0.0,
        range_loss_ul=torch.zeros(p.num_cells, p.num_ues, dtype=real),
        tx_powers=powers,
    )
    assert interference.dtype == complex_dtype
    assert torch.count_nonzero(interference) > 0
    delivered, tx_powers, feedback_cov, post = receiver_cell_ul(
        p,
        link,
        slot=0,
        user_tbs=torch.zeros(p.num_ues, dtype=real),
        serving_cell=0,
        range_loss_ul=torch.zeros(p.num_cells, p.num_ues, dtype=real),
        H_mat=channel[:1].permute(1, 2, 3, 0),
        ues_cell=[0],
        R_cov_cell=interference[..., 0],
        tx_powers=powers,
        generator=torch.Generator().manual_seed(0),
    )
    for output in (delivered, tx_powers, feedback_cov, post):
        assert output.dtype == real
        assert output.device.type == "cpu"
    expected_cov = torch.full((p.num_prbgs,), 0.5, dtype=real)
    expected_cov[0] = 0.75
    torch.testing.assert_close(feedback_cov, expected_cov)
    ranks = link.schedule.rank[0, 0, 0].to(torch.long)
    signal = torch.where(ranks == 1, 9.0, (9.0 + 2.25) / 2).to(real)
    torch.testing.assert_close(post[:, 0], signal / expected_cov)
    assert bool(post[:, 1:].isnan().all())


def _p() -> SimParams:
    return sim_params(num_tiers=0, num_ues_cell=2, simulation_mode=2)


def test_fb_cov_follows_the_configured_precision() -> None:
    """``_ul_fb_cov`` feeds the UL feedback's noise covariance — it must not round.

    Asserted against whatever precision is *configured*, not against float64: this
    suite pins CPU but leaves the dtype at the float32 default, while high-precision callers
    explicitly select float64. A hardcoded float64 bound would fail here for the
    right reason and pass under the high-precision profile for the wrong one. Before the fix
    this returned float32 under *both* profiles.
    """
    p = _p()
    nb, na, sz = p.num_tx, p.num_prbgs, p.sched_alloc_size
    R = torch.zeros(nb, nb, na * sz * 12, dtype=torch.complex128)
    val = 1.2345678901234567e-13
    R[range(nb), range(nb), :] = val

    out = _ul_fb_cov(p, R, na, sz)
    exact = val + p.noise_floor_sc_ul

    assert out.dtype == REAL, "must follow the owned precision"
    eps = torch.finfo(REAL).eps
    assert abs(float(out[0]) - exact) / exact < 8.0 * eps


def test_receiver_post_sinr_keeps_double_precision() -> None:
    """The receiver's post-SINR buffer feeds closed-loop power control, not just logs."""
    p = _p()
    ul = init_link_state(p, "ul")
    nb, na, sz = p.num_tx, p.num_prbgs, p.sched_alloc_size
    num_sc = na * sz * 12

    _, _, r_cov_ue_fb, post_sinr_lin = receiver_cell_ul(
        p,
        ul,
        slot=0,
        user_tbs=torch.zeros(p.num_ues, dtype=REAL),
        serving_cell=0,
        range_loss_ul=torch.full((p.num_cells, p.num_ues), -100.0, dtype=REAL),
        H_mat=torch.zeros(
            p.num_tx, p.num_rx, num_sc, len(range(p.num_ues)), dtype=torch.complex128
        ),
        ues_cell=list(range(p.num_ues)),
        R_cov_cell=torch.zeros(nb, nb, num_sc, dtype=torch.complex128),
        tx_powers=torch.full((p.num_ues,), 10.0, dtype=REAL),
        generator=torch.Generator().manual_seed(1),
    )

    assert post_sinr_lin.dtype == REAL
    assert r_cov_ue_fb.dtype == REAL

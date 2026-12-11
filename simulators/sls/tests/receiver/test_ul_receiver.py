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
from aerial_sls.harq import ChaseHarq, HarqIr, NoHarq
from aerial_sls.harq.mac import step_uplink_harq
from aerial_sls.receiver.ul_interference import cov_matrix_other_cell_ul
from aerial_sls.receiver.ul_receive import (
    _ul_harq_combine,
    _ul_olla_update,
    receiver_cell_ul,
)
from aerial_sls.sim_params import SimParams
from aerial_sls.state import LinkState, init_link_state


def _setup() -> tuple[SimParams, LinkState]:
    p = sim_params(num_tiers=0, num_ues_cell=3, harq_mode="ir")
    ul = init_link_state(p, "ul")
    return p, ul


def test_ul_olla_clamps_at_lower_bound() -> None:
    p, ul = _setup()
    lower = 10 ** (-0.1 * 6)
    ul.olla_offsets[0, 0] = lower * 1.01

    _ul_olla_update(p, ul, 0, True, 1, [(0, 0)])

    assert float(ul.olla_offsets[0, 0]) == pytest.approx(lower)


def test_ul_olla_clamps_at_upper_bound() -> None:
    p, ul = _setup()
    upper = 10 ** (0.1 * 6)
    ul.olla_offsets[0, 0] = upper * (1 + 1 / p.olla.step_up) / 2
    assert p.phy is not None
    max_mcs = int(p.phy.mcs_table[:, 0].max())

    _ul_olla_update(p, ul, 0, False, max_mcs - 1, [(0, 0)])

    assert float(ul.olla_offsets[0, 0]) == pytest.approx(upper)


@pytest.mark.parametrize(
    ("model_type", "expected", "expected_mcs", "n_rx_tx"),
    [
        (NoHarq, torch.full((12, 1), 2.0), 8, 1),
        (ChaseHarq, torch.full((12, 1), 3.0), 8, 1),
        (HarqIr, torch.cat([torch.full((12, 1), 2.0), torch.ones(12, 1)], dim=1), 4, 2),
    ],
)
def test_ul_uses_selected_harq_combiner(
    model_type: type[NoHarq] | type[ChaseHarq] | type[HarqIr],
    expected: torch.Tensor,
    expected_mcs: int,
    n_rx_tx: int,
) -> None:
    p, ul = _setup()
    ue = i_prbg = pos = 0
    process = ul.harq.reserve_process(ue)
    assert process is not None
    ul.harq.allocation_mask[ue, process, i_prbg] = True
    ul.harq.num_attempts[ue, process] = 1
    ul.harq.sinr_buffer[ue, process, :12, :1] = 1
    ul.harq.sinr_rows[ue, process] = 12
    ul.harq.sinr_cols[ue, process] = 1
    ul.schedule.served_processes[0, pos, i_prbg] = process

    assert p.phy is not None
    combined, mcs, _, _, _, actual_n_rx_tx = _ul_harq_combine(
        ul,
        0,
        i_prbg,
        pos,
        ue,
        8,
        torch.full((12, 1), 2.0),
        model_type(p.harq),
        p.phy.mcs_table,
    )

    assert torch.equal(combined, expected)
    assert mcs == expected_mcs
    assert actual_n_rx_tx == n_rx_tx


def test_cov_matrix_shape() -> None:
    p, ul = _setup()
    num_sc = p.num_prbgs * p.sched_alloc_size * 12
    num_bs_rx = p.num_tx
    R = cov_matrix_other_cell_ul(
        p,
        ul,
        cir_accel=None,
        r_cov_ul_weak=torch.ones(p.num_cells, p.num_ues),
        serving_cell_ssp=torch.zeros(p.num_ues, dtype=torch.long),
        t_slot=0.0,
        range_loss_ul=torch.zeros(p.num_cells, p.num_ues),
        tx_powers=torch.full((p.num_ues,), 23.0),
    )
    assert R.shape == (num_bs_rx, num_bs_rx, num_sc, p.num_cells)


def test_scheduled_weak_interferers_produce_the_analytic_hermitian_covariance() -> None:
    p, link = _setup()
    link.schedule.served_ues[1, :2, 0] = torch.tensor([1, 2])
    link.schedule.served_ues[2, 0, 1] = 3
    serving = torch.zeros(p.num_ues, dtype=torch.long)
    serving[1:3] = 1
    serving[3] = 2
    weak = torch.zeros(p.num_cells, p.num_ues)
    weak[0, 1:4] = torch.tensor([0.25, 0.5, 0.75])
    weak[2, 1:3] = torch.tensor([0.1, 0.2])
    powers = torch.zeros(p.num_ues)
    powers[1:4] = torch.tensor([0.0, 10.0, 20.0])
    covariance = cov_matrix_other_cell_ul(
        p,
        link,
        cir_accel=None,
        r_cov_ul_weak=weak,
        serving_cell_ssp=serving,
        t_slot=0.0,
        range_loss_ul=torch.zeros(p.num_cells, p.num_ues),
        tx_powers=powers,
    )
    expected = torch.zeros_like(covariance)
    subcarriers = p.sched_alloc_size * 12
    identity = torch.eye(p.num_tx, dtype=covariance.dtype)[..., None]
    expected[:, :, :subcarriers, 0] = 5.25 * identity
    expected[:, :, subcarriers : 2 * subcarriers, 0] = 75.0 * identity
    expected[:, :, :subcarriers, 2] = 2.1 * identity
    torch.testing.assert_close(covariance, expected)
    torch.testing.assert_close(covariance, covariance.transpose(0, 1).conj())
    assert torch.count_nonzero(covariance) > 0
    assert bool((covariance.diagonal(dim1=0, dim2=1).real >= 0).all())


@pytest.mark.parametrize("mcs", [0, 9, 27])
@pytest.mark.parametrize("ack", [False, True], ids=["nack", "ack"])
def test_ul_receiver_delivers_scheduled_bits_only_for_real_eesm_acks(mcs: int, ack: bool) -> None:
    p, link = _setup()
    num_sc = p.num_prbgs * p.sched_alloc_size * 12
    p.noise_floor_sc_ul = 1.0
    link.schedule.served_ues[0, 0, 0] = 0
    link.schedule.rank[0, 0, 0, 0] = 1
    link.schedule.mcs[0, 0, 0, 0] = mcs
    link.schedule.tbs[0, 0, 0, 0] = 1000.0
    link.tx_precoder[0, 0, 0, :, 0, 0] = 1
    h = torch.zeros(p.num_tx, p.num_rx, num_sc, 1, dtype=torch.complex64)
    h[0, 0] = 32.0 if ack else 0.1
    tbs, _, _, post = receiver_cell_ul(
        p,
        link,
        slot=0,
        user_tbs=torch.zeros(p.num_ues),
        serving_cell=0,
        range_loss_ul=torch.zeros(p.num_cells, p.num_ues),
        H_mat=h,
        ues_cell=[0],
        R_cov_cell=torch.zeros(p.num_tx, p.num_tx, num_sc, dtype=h.dtype),
        tx_powers=torch.zeros(p.num_ues),
        generator=torch.Generator().manual_seed(0),
    )
    assert float(tbs[0]) == (1000.0 if ack else 0.0)
    assert torch.count_nonzero(tbs[1:]) == 0
    assert bool(link.harq.ack_nack[0, 0, 0]) == ack
    assert float(post[0, 0]) == pytest.approx(1024.0 if ack else 0.01, rel=1e-4)
    assert post[1:, 0].isnan().all()
    assert bool(link.harq.process_occupied[0].any()) != ack


@pytest.mark.parametrize("retransmission", [False, True])
@pytest.mark.parametrize("probability", [float("nan"), float("inf"), -float("inf"), -0.1, 1.1])
def test_ul_invalid_bler_preserves_rng_and_outcome_state(
    monkeypatch: pytest.MonkeyPatch, probability: float, retransmission: bool
) -> None:
    """Reject invalid UL decoding probabilities without committing an outcome."""
    p = sim_params(
        num_tiers=0,
        num_ues_cell=1,
        bs_ant=(1, 1),
        bs_subarray=(1, 1),
        bw_dl_mhz=20,
        simulation_mode=2,
        harq_mode="ir",
    )
    link = init_link_state(p, "ul")
    p.noise_floor_sc_ul = 1.0
    link.schedule.served_ues[0, 0, 0] = 0
    link.schedule.rank[0, 0, 0, 0] = 1
    link.schedule.mcs[0, 0, 0, 0] = 8
    link.schedule.tbs[0, 0, 0, 0] = 1000.0
    link.tx_precoder[0, 0, 0, :, 0, 0] = 1
    if retransmission:
        step_uplink_harq(
            link.harq,
            ue=0,
            process=None,
            allocation=0,
            slot=0,
            rank=1,
            mcs=8,
            nack=True,
            n_attempts=0,
            coded_tbs=1000.0,
            payload_bits=1000.0,
            sinr=torch.ones(p.sched_alloc_size * 12, 1),
            max_retrans=3,
        )
        link.schedule.served_processes[0, 0, 0] = 0
    fields = (
        "ack_nack",
        "process_occupied",
        "allocation_mask",
        "num_attempts",
        "sinr_buffer",
        "sinr_rows",
        "sinr_cols",
        "payload_bits",
        "coded_tbs",
    )
    before = {name: getattr(link.harq, name).clone() for name in fields}
    olla_before = link.olla_offsets.clone()
    user_tbs = torch.full((p.num_ues,), 1234.0)
    generator = torch.Generator().manual_seed(42)
    rng_before = generator.get_state().clone()
    num_sc = p.num_prbgs * p.sched_alloc_size * 12
    channel = torch.ones(p.num_tx, p.num_rx, num_sc, 1, dtype=p.runtime.complex_dtype)
    monkeypatch.setattr(
        "aerial_sls.receiver.ul_receive.eesm_rx", lambda *args, **kwargs: probability
    )
    process = 0 if retransmission else None
    with pytest.raises(FloatingPointError, match=f"UE 0, process {process}, slot 1"):
        receiver_cell_ul(
            p,
            link,
            slot=1,
            user_tbs=user_tbs,
            serving_cell=0,
            range_loss_ul=torch.zeros(p.num_cells, p.num_ues),
            H_mat=channel,
            ues_cell=[0],
            R_cov_cell=torch.zeros(p.num_tx, p.num_tx, num_sc, dtype=channel.dtype),
            tx_powers=torch.zeros(p.num_ues),
            generator=generator,
        )
    assert torch.equal(generator.get_state(), rng_before)
    assert bool((user_tbs == 1234.0).all())
    assert torch.equal(link.olla_offsets, olla_before)
    for name, value in before.items():
        assert torch.equal(getattr(link.harq, name), value), name

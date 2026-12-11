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

from typing import Any

import pytest
import torch

from _sim_params import sim_params
from aerial_sls.receiver.ce_error import apply_ce_error
from aerial_sls.receiver.ul_receive import receiver_cell_ul
from aerial_sls.state import init_link_state


def _make_table() -> torch.Tensor:
    """Minimal 2-point NMSE table: SNR [-10, 30] → NMSE [-3, -27] dB."""
    return torch.tensor([[-10.0, 30.0], [-3.0, -27.0]], dtype=torch.float32)


@pytest.mark.parametrize("shape", [(4, 2, 16), (8, 4, 32)])
def test_ce_error_matches_interpolated_nmse_noise_for_multiple_channel_shapes(
    shape: tuple[int, int, int],
) -> None:
    receive, layers, samples = shape
    bf_h = torch.ones(shape, dtype=torch.complex64)
    snr_db = torch.tensor([-10.0, 10.0, 30.0]).repeat((samples + 2) // 3)[:samples]
    covariance = layers / (10.0 ** (snr_db / 10.0))
    r_cov = torch.eye(receive, dtype=torch.complex64)[..., None] * covariance
    out = apply_ce_error(bf_h, _make_table(), r_cov, generator=torch.Generator().manual_seed(0))

    generator = torch.Generator().manual_seed(0)
    draws = torch.complex(
        torch.randn(shape, generator=generator), torch.randn(shape, generator=generator)
    )
    expected_nmse_db = torch.tensor([-3.0, -15.0, -27.0]).repeat((samples + 2) // 3)[:samples]
    expected = bf_h + draws * (10.0 ** (expected_nmse_db / 20.0)) / (2.0**0.5)
    torch.testing.assert_close(out, expected)
    assert out.shape == shape
    assert out.dtype == bf_h.dtype
    assert out.device == bf_h.device
    assert not torch.equal(out, bf_h)


def test_apply_ce_error_zero_nmse_is_identity() -> None:
    bf_h = torch.ones(4, 2, 16, dtype=torch.complex64)
    r_cov = torch.eye(4, dtype=torch.complex64).unsqueeze(-1).expand(-1, -1, 16).clone()
    table = torch.tensor([[-10.0, 30.0], [-100.0, -100.0]], dtype=torch.float32)
    out = apply_ce_error(bf_h, table, r_cov, generator=torch.Generator().manual_seed(1))
    assert torch.allclose(out, bf_h, atol=1e-4), "Near-zero NMSE should barely perturb"


def test_nmse_tables_absent_when_flag_off() -> None:
    p = sim_params()
    assert p.nmse_vs_sinr is None
    assert p.nmse_vs_sinr_srs is None


def test_nmse_tables_present_when_flag_on() -> None:
    p = sim_params(include_ce_error_model=1)
    assert p.nmse_vs_sinr is not None
    assert p.nmse_vs_sinr.shape == (2, 41)
    assert float(p.nmse_vs_sinr[0, 0]) == -10.0
    assert float(p.nmse_vs_sinr[0, -1]) == 30.0
    nmse = p.nmse_vs_sinr[1]
    assert (nmse[:-1] > nmse[1:]).all(), "NMSE must decrease monotonically with SNR"
    assert p.nmse_vs_sinr_srs is None  # SRS table only when srs_or_csirs_based_dl_bf==1


@pytest.mark.parametrize("noise_power", [0.5, 2.0])
def test_ul_ce_error_flag_changes_nonzero_sinr_by_the_nmse_variance(
    monkeypatch: pytest.MonkeyPatch, noise_power: float
) -> None:
    p = sim_params(num_tiers=0, num_ues_cell=1, include_ce_error_model=1)
    p.noise_floor_sc_ul = noise_power
    p.nmse_vs_sinr = torch.tensor([[-10.0, 30.0], [-6.020599913, -6.020599913]])
    samples = p.num_prbgs * p.sched_alloc_size * 12
    h = torch.zeros(p.num_tx, p.num_rx, samples, 1, dtype=torch.complex64)
    h[0, 0] = 2.0
    draws = 0

    def fixed_draw(*shape: int, **kwargs: Any) -> torch.Tensor:
        nonlocal draws
        draws += 1
        kwargs.pop("generator", None)
        return torch.full(shape, 1.0 if draws % 2 else 0.0, **kwargs)

    monkeypatch.setattr(torch, "randn", fixed_draw)
    sinrs = []
    for enabled in (False, True):
        p.include_ce_error_model = enabled
        link = init_link_state(p, "ul")
        link.schedule.served_ues[0, 0, 0] = 0
        link.schedule.rank[0, 0, 0, 0] = 1
        link.schedule.mcs[0, 0, 0, 0] = 0
        link.schedule.tbs[0, 0, 0, 0] = 400
        link.tx_precoder[0, 0, 0, :, 0, 0] = 1
        _, _, _, post = receiver_cell_ul(
            p,
            link,
            slot=0,
            user_tbs=torch.zeros(p.num_ues),
            serving_cell=0,
            range_loss_ul=torch.zeros(p.num_cells, p.num_ues),
            H_mat=h,
            ues_cell=[0],
            R_cov_cell=torch.zeros(p.num_tx, p.num_tx, samples, dtype=h.dtype),
            tx_powers=torch.zeros(p.num_ues),
            generator=torch.Generator().manual_seed(5),
        )
        sinrs.append(float(post[0, 0]))
        assert post[1:, 0].isnan().all()
    std = (0.25 * 4.0 / p.num_tx / 2.0) ** 0.5
    expected_with_error = ((2.0 + std) ** 2 + (p.num_tx - 1) * std**2) / noise_power
    assert sinrs[0] == pytest.approx(4.0 / noise_power, rel=1e-5)
    assert sinrs[1] == pytest.approx(expected_with_error, rel=1e-5)
    assert sinrs[1] != pytest.approx(sinrs[0])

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

"""Total-cell power is conserved independently of ports, layers and sampling."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TypedDict, cast

import pytest
import torch

from aerial_sls import Channel, Csi, Harq, Phy, RuntimeContext, Scene, Scheduler, Traffic
from aerial_sls.api._params_builder import build_params
from aerial_sls.channel.model import _compute_attach_fields
from aerial_sls.feedback.csirs import _build_interference_cov, generate_user_feedback_prbg
from aerial_sls.feedback.process import FeedbackProcess
from aerial_sls.receiver.receive_batch import _cfr_matrices
from aerial_sls.scheduler.greedy.algorithm import _reported_effective_channel
from aerial_sls.scheduler.precoding import post_rzf_sinr, rzf_precoder
from aerial_sls.sim_params import SimParams


def _params(
    *, num_tx: int = 4, granularity: str = "subcarrier", allocation: int = 16, bandwidth: int = 100
) -> SimParams:
    p = build_params(
        scene=Scene(num_tiers=0, num_ues_cell=1, bs_ant=(1, 2), bs_subarray=(1, 1)),
        channel=Channel(backend="native", freq_granularity=granularity),
        csi=Csi(type="perfect", max_rank=1),
        harq=Harq(),
        scheduler=Scheduler(allocation_size_rbs=allocation),
        traffic=Traffic(),
        phy=Phy(bandwidth_mhz=bandwidth, tx_power_dbm=10 * math.log10(3276)),
        runtime=RuntimeContext(device="cpu", dtype=torch.float64),
        build_codebook=False,
        build_phy=False,
    )
    return replace(p, num_ues=1, num_tx=num_tx, num_rx=2, noise_floor_sc=1.0)


class _AttachFields(TypedDict):
    geometry_snr: torch.Tensor
    geometry_sir: torch.Tensor
    geometry_sinr: torch.Tensor
    range_loss: torch.Tensor
    strong_interferers: torch.Tensor
    r_cov_pow_cell_nfb: torch.Tensor
    r_cov_weak: torch.Tensor


def _attach(
    p: SimParams, gains: tuple[float, ...] = (1.0, 0.5, 0.25)
) -> tuple[_AttachFields, torch.Tensor]:
    bins = p.size_fft if p.freq_granularity == "subcarrier" else p.n_freq
    h = (
        torch.tensor(gains, dtype=torch.float64)[None, :, None, None, None]
        .expand(1, len(gains), bins, p.num_rx, p.num_tx)
        .to(torch.complex128)
    )
    p = replace(p, num_cells=len(gains))
    fields = _compute_attach_fields(
        p, [([0], h)], torch.zeros(len(gains), 1, dtype=torch.float64), []
    )
    return cast(_AttachFields, fields), h


@pytest.mark.parametrize("num_tx", [1, 2, 4, 8])
@pytest.mark.parametrize("granularity", ["subcarrier", "prb", "prbg"])
def test_geometry_uses_one_milliwatt_per_tone_and_isotropic_port_power(
    num_tx: int, granularity: str
) -> None:
    p = _params(num_tx=num_tx, granularity=granularity)
    fields, _ = _attach(p)
    assert fields["geometry_snr"] is not None
    assert float(fields["geometry_snr"][0]) == pytest.approx(0.0, abs=1e-10)
    assert fields["geometry_sir"] is not None
    assert float(fields["geometry_sir"][0]) == pytest.approx(5.05149978319906, abs=1e-10)
    assert fields["geometry_sinr"] is not None
    assert float(fields["geometry_sinr"][0]) == pytest.approx(-1.180993120779945, abs=1e-10)
    torch.testing.assert_close(
        fields["range_loss"], torch.zeros(3, 1, dtype=torch.float64), atol=1e-10, rtol=0
    )


def test_power_change_raises_snr_but_not_sir() -> None:
    p = _params()
    before, _ = _attach(p)
    after, _ = _attach(replace(p, tx_power_dl=p.tx_power_dl + 3))
    assert float(after["geometry_snr"][0] - before["geometry_snr"][0]) == pytest.approx(3.0)
    torch.testing.assert_close(after["geometry_sir"], before["geometry_sir"])
    assert p.noise_floor_sc == 1.0


def test_narrower_carrier_distributes_the_same_budget_over_its_physical_tones() -> None:
    p = _params(bandwidth=10)
    fields, _ = _attach(p)
    assert fields["geometry_snr"] is not None
    assert float(fields["geometry_snr"][0]) == pytest.approx(10.559514053291503, abs=1e-10)


@pytest.mark.parametrize("allocation", [1, 16, 32])
def test_unschedulable_carrier_prbs_do_not_boost_the_remaining_tones(allocation: int) -> None:
    p = _params(allocation=allocation)
    fields, _ = _attach(p)
    assert fields["geometry_snr"] is not None
    assert float(fields["geometry_snr"][0]) == pytest.approx(0.0, abs=1e-10)
    assert fields["range_loss"] is not None
    assert float(fields["range_loss"][0, 0]) == pytest.approx(0.0, abs=1e-10)


@pytest.mark.parametrize("rank", [1, 2])
def test_receiver_keeps_unit_total_precoder_power_without_another_port_division(rank: int) -> None:
    p = replace(_params(), num_rx=4)
    fields, _ = _attach(p)
    h = torch.eye(4, dtype=torch.complex128).expand(3, p.size_fft, 4, 4)
    assert fields["range_loss"] is not None
    serving, _ = _cfr_matrices(
        h_mat=h,
        serving=0,
        strong=set(),
        range_loss=fields["range_loss"][:, 0],
        freq_idx=p.subcarrier_inds,
        num_cells=3,
        total_res=p.total_res,
        num_rx=4,
        num_tx=4,
    )
    precoder = rzf_precoder(torch.eye(4, dtype=torch.complex128)[:, :rank], 0.01)
    radiated_power_per_tone = (serving @ precoder).abs().square().sum(dim=(-1, -2))
    torch.testing.assert_close(
        radiated_power_per_tone, torch.ones(p.total_res, dtype=torch.float64), atol=1e-10, rtol=0
    )
    assert float(radiated_power_per_tone.sum()) == pytest.approx(3264.0)


def test_warmup_interference_uses_isotropic_transmit_covariance() -> None:
    p = _params()
    channel = torch.ones(3, 2, 2, 4, dtype=torch.complex128)
    channel[0] = 0
    channel[2] = 0
    eye = torch.eye(2, dtype=torch.complex128)
    covariance = _build_interference_cov(
        p, torch.zeros(3, dtype=torch.float64), channel, 0, 2, 3, 2, eye
    )
    expected = torch.tensor([[2.0, 1.0], [1.0, 2.0]], dtype=torch.complex128).expand(2, 2, 2)
    torch.testing.assert_close(covariance, expected)


def test_weak_interference_covariance_matches_geometry_power() -> None:
    p = replace(_params(), select_strong_interferers=1, traffic_model=1)
    fields, _ = _attach(p, gains=(8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0))
    assert fields["strong_interferers"] is not None
    assert fields["strong_interferers"][0].tolist() == [1, 2, 3, 4, 5]
    expected = torch.arange(7, 0, -1, dtype=torch.float64).square()
    assert fields["r_cov_pow_cell_nfb"] is not None
    torch.testing.assert_close(fields["r_cov_pow_cell_nfb"][1:, 0], expected)
    assert fields["r_cov_weak"] is not None
    assert float(fields["r_cov_weak"][0]) == pytest.approx(5.0)


def test_warmup_feedback_retains_coherent_array_gain_with_total_cell_power() -> None:
    p = _params()
    fields, channel = _attach(p, gains=(1.0, 0.0, 0.0))
    assert fields["range_loss"] is not None
    report = generate_user_feedback_prbg(
        1,
        p,
        fields["range_loss"][:, 0],
        channel[0],
        None,
        serving_cell=0,
        process=FeedbackProcess("perfect", 1, 1, 0, ("D",)),
    )
    # Four coherent TX ports and two coherently combined RX ports give gain eight.
    assert report.reported_sinr is not None
    expected = torch.full_like(report.reported_sinr[0, :, 0], 8 / 10**0.05)
    torch.testing.assert_close(report.reported_sinr[0, :, 0], expected)


def test_thermal_noise_remains_per_physical_subcarrier() -> None:
    p = build_params(
        scene=Scene(),
        channel=Channel(backend="native"),
        csi=Csi(),
        harq=Harq(),
        scheduler=Scheduler(),
        traffic=Traffic(),
        phy=Phy(),
        runtime=RuntimeContext(device="cpu"),
        build_codebook=False,
        build_phy=False,
    )
    assert 10 * math.log10(p.noise_floor_sc) == pytest.approx(-120.22878745280337)


def test_perfect_rank_two_reference_becomes_a_unit_total_power_transmission() -> None:
    p = replace(_params(), max_ue_rank=2, sinr_gap_cqi_db=0.0)
    fields, channel = _attach(p, gains=(1.0, 0.0, 0.0))
    channel = channel.clone()
    channel[0, 0] = 0
    channel[0, 0, :, 0, 0] = math.sqrt(8)
    channel[0, 0, :, 1, 1] = 2
    assert fields["range_loss"] is not None
    report = generate_user_feedback_prbg(
        1,
        p,
        fields["range_loss"][:, 0],
        channel[0],
        None,
        serving_cell=0,
        process=FeedbackProcess("perfect", 2, 1, 0, ("D",)),
    )
    assert report.reported_precoder is not None
    beams = report.reported_precoder[:, :2, 0, 1]
    assert report.reported_sinr is not None
    reference = report.reported_sinr[:2, 0, 1]
    torch.testing.assert_close(reference, torch.tensor([8.0, 4.0], dtype=torch.float64))
    effective = _reported_effective_channel(beams, reference, 2, "perfect")
    precoder = rzf_precoder(effective, 0.01)
    assert float(precoder.abs().square().sum()) == pytest.approx(1.0)
    torch.testing.assert_close(
        post_rzf_sinr(effective, precoder),
        torch.tensor([4.0, 2.0], dtype=torch.float64),
        atol=1e-10,
        rtol=0,
    )

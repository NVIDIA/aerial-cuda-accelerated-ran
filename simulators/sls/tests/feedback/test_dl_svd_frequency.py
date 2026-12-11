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

"""SVD downlink feedback preserves allocation coverage at each frequency resolution."""

from __future__ import annotations

import pytest
import torch

from aerial_sls import Channel, Csi, Harq, Phy, Scene, Scheduler, Traffic
from aerial_sls.api._params_builder import build_params
from aerial_sls.feedback.csirs import generate_user_feedback_prbg
from aerial_sls.feedback.process import CsiSource, FeedbackProcess

COMPLEX = torch.complex64
REAL = torch.float32


@pytest.mark.parametrize("source", ["perfect", "srs"])
@pytest.mark.parametrize("warmup", [False, True], ids=["periodic", "warmup"])
@pytest.mark.parametrize(
    ("granularity", "rbs_per_prbg", "samples_per_allocation"),
    [
        pytest.param("subcarrier", None, 192, id="subcarrier"),
        pytest.param("prb", None, 16, id="prb"),
        pytest.param("prbg", None, 1, id="prbg-16-rbs"),
        pytest.param("prbg", 4, 4, id="prbg-4-rbs"),
    ],
)
def test_dl_svd_feedback_maps_every_channel_and_covariance_sample(
    source: CsiSource,
    warmup: bool,
    granularity: str,
    rbs_per_prbg: int | None,
    samples_per_allocation: int,
) -> None:
    p = build_params(
        scene=Scene(
            num_tiers=0,
            num_ues_cell=1,
            bs_ant=(1, 1),
            bs_subarray=(1, 1),
            ue_ant=(1, 1),
        ),
        channel=Channel(backend="native", freq_granularity=granularity, rbs_per_prbg=rbs_per_prbg),
        csi=Csi(type="perfect"),
        harq=Harq(),
        scheduler=Scheduler(),
        traffic=Traffic(),
        phy=Phy(bandwidth_mhz=100),
        build_codebook=False,
        build_phy=False,
    )
    assert p.num_prbgs == 17
    assert p.max_rbs_scheduled == 272
    assert p.scheduler_allocation_size_rbs == 16
    assert p.freq_samples_per_prbg == samples_per_allocation
    assert p.n_freq == 17 * samples_per_allocation

    frequency = torch.arange(p.n_freq, dtype=REAL) / p.n_freq
    gains = torch.stack((2.0 + frequency, 1.0 + 0.2 * frequency), dim=-1)
    interference = torch.stack((0.5 + frequency.square(), 0.8 + 0.5 * frequency), dim=-1)
    serving_channel = torch.diag_embed(gains).to(COMPLEX)
    axis_length = p.size_fft if granularity == "subcarrier" else p.n_freq
    channel = torch.full((p.num_cells, axis_length, 2, 2), 50.0, dtype=COMPLEX)
    occupied = p.subcarrier_inds if granularity == "subcarrier" else slice(None)
    channel[0, occupied] = serving_channel
    channel[1, occupied] = torch.diag_embed(interference.sqrt()).to(COMPLEX)
    channel[2, occupied] = 0
    periodic_covariance = torch.linspace(0.8, 1.6, 17, dtype=REAL)

    report = generate_user_feedback_prbg(
        int(warmup),
        p,
        torch.zeros(p.num_cells, dtype=REAL),
        channel,
        None if warmup else periodic_covariance,
        serving_cell=0,
        process=FeedbackProcess(source, 2, 1, 0, ("D",)),
    )

    assert report.source == source
    assert report.measured_direction == "dl"
    expected_rank = (
        torch.full((17,), 2.0, dtype=REAL) if source == "srs" else torch.tensor(2.0, dtype=REAL)
    )
    torch.testing.assert_close(report.reported_rank, expected_rank)
    torch.testing.assert_close(
        report.channel_estimate, serving_channel.reshape(17, samples_per_allocation, 2, 2)
    )
    covariance = (
        interference / p.num_tx + p.noise_floor_sc
        if warmup
        else periodic_covariance.repeat_interleave(samples_per_allocation)[:, None]
    )
    expected_sinr = (gains.square() / covariance).reshape(17, samples_per_allocation, 2).mean(
        dim=1
    ) / 10.0 ** (0.1 * p.sinr_gap_cqi_db)
    for rank in (1, 2):
        assert report.reported_sinr is not None
        torch.testing.assert_close(
            report.reported_sinr[:rank, :, rank - 1], expected_sinr[:, :rank].mT
        )
        assert report.reported_precoder is not None
        torch.testing.assert_close(
            report.reported_precoder[:, :rank, :, rank - 1],
            torch.eye(2, dtype=COMPLEX)[:, :rank, None].expand(-1, -1, 17),
        )
    for value in (report.channel_estimate, report.reported_precoder, report.reported_sinr):
        assert value is not None
        assert value.device == channel.device
    assert report.channel_estimate is not None
    assert report.reported_precoder is not None
    assert report.channel_estimate.dtype == report.reported_precoder.dtype == COMPLEX
    assert report.reported_sinr is not None
    assert report.reported_sinr.dtype == REAL

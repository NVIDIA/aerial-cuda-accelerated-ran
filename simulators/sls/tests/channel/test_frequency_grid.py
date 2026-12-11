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

"""Physical occupied frequencies do not depend on channel sampling density."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from aerial_sls import Channel, Csi, Harq, Phy, RuntimeContext, Scene, Scheduler, Traffic
from aerial_sls.api._params_builder import build_params
from aerial_sls.channel.gpu3gpp.channel import Gpu3gppChannel
from aerial_sls.channel.model import _compute_attach_fields
from aerial_sls.geometry.sites import place_base_station_sites
from aerial_sls.geometry.ue import place_user_equipment
from aerial_sls.receiver.receive_batch import _cfr_matrices
from aerial_sls.shared.math import make_generator
from aerial_sls.sim_params import SimParams


def _params(
    bandwidth: int = 100,
    scs: int = 30,
    granularity: str = "subcarrier",
    rbs_per_prbg: int | None = None,
) -> SimParams:
    return build_params(
        scene=Scene(num_tiers=0, num_ues_cell=1, bs_ant=(1, 1), bs_subarray=(1, 1)),
        channel=Channel(backend="native", freq_granularity=granularity, rbs_per_prbg=rbs_per_prbg),
        csi=Csi(),
        harq=Harq(),
        scheduler=Scheduler(),
        traffic=Traffic(),
        phy=Phy(bandwidth_mhz=bandwidth, subcarrier_spacing_khz=scs),
        runtime=RuntimeContext(device="cpu", dtype=torch.float64),
        build_codebook=False,
        build_phy=False,
    )


@pytest.mark.parametrize(
    ("bandwidth", "scs", "first", "last"),
    [(100, 30, 416, 3679), (10, 30, 160, 351), (10, 15, 224, 799), (50, 15, 512, 3583)],
)
def test_occupied_bins_are_centred_on_fft_not_nominal_rf_bandwidth(
    bandwidth: int, scs: int, first: int, last: int
) -> None:
    p = _params(bandwidth, scs)
    assert p.subcarrier_inds.tolist() == list(range(first, last + 1))
    assert p.guard_band_length == first
    assert p.subcarrier_inds_mid.tolist() == list(range(first + 6, last + 1, 12))
    assert first + last == p.size_fft - 1


@pytest.mark.parametrize(
    ("granularity", "group_rbs", "first", "step", "count"),
    [("prb", None, 422, 12, 272), ("prbg", 4, 440, 48, 68), ("prbg", 16, 512, 192, 17)],
)
def test_coarse_samples_represent_midpoints_of_the_same_physical_band(
    granularity: str, group_rbs: int | None, first: int, step: int, count: int
) -> None:
    p = _params(granularity=granularity, rbs_per_prbg=group_rbs)
    assert p.guard_band_length == 416
    assert p.subcarrier_inds.tolist() == [first + step * i for i in range(count)]
    assert p.subcarrier_inds_mid.tolist() == list(range(422, 3680, 12))
    assert p.subcarrier_inds.numel() == p.n_freq


def test_receiver_selects_expected_delayed_path_frequencies() -> None:
    p = _params()
    # A 1/122.88 MHz delay gives a hand-checkable 2pi/4096 phase step.
    bins = torch.arange(4096, dtype=torch.float64) - 2048
    h = torch.exp(-2j * torch.pi * bins / 4096)[None, :, None, None].expand(3, -1, 1, 1)
    serving, interference = _cfr_matrices(
        h_mat=h,
        serving=0,
        strong={1},
        range_loss=torch.zeros(3),
        freq_idx=p.subcarrier_inds,
        num_cells=3,
        total_res=p.total_res,
        num_rx=1,
        num_tx=1,
    )
    expected_edges = torch.exp(
        -2j * torch.pi * torch.tensor([-1632.0, 1631.0], dtype=torch.float64) / 4096
    )
    torch.testing.assert_close(serving[[0, -1], 0, 0], expected_edges.to(torch.complex128))
    torch.testing.assert_close(interference[1], serving)


def test_attachment_ignores_guard_bins_for_serving_selection_and_weak_covariance() -> None:
    p = replace(
        _params(),
        num_cells=8,
        num_ues=1,
        num_tx=1,
        num_rx=1,
        select_strong_interferers=1,
        traffic_model=1,
    )
    h = torch.full((1, 8, 4096, 1, 1), 1000.0, dtype=torch.complex128)
    h[:, :, 416:3680] = torch.arange(8, 0, -1, dtype=torch.float64)[None, :, None, None, None]
    h[:, 7, :416] = 1e6
    fields = _compute_attach_fields(p, [([0], h)], torch.zeros(8, 1, dtype=torch.float64), [])
    assert int(fields["serving_cell"][0]) == 0
    torch.testing.assert_close(
        fields["coupling_loss"][:, 0], 20 * torch.log10(torch.arange(8, 0, -1, dtype=torch.float64))
    )
    weak = fields["r_cov_pow_cell_nfb"][:, 0]
    gain = 10 ** (p.tx_power_dl / 10) / (12 * p.max_rbs_allowed)
    torch.testing.assert_close(
        weak[1:], gain * torch.arange(7, 0, -1, dtype=torch.float64).square()
    )


@pytest.mark.parametrize("granularity", ["prb", "prbg"])
def test_attachment_does_not_index_already_sampled_channels_as_fft_bins(granularity: str) -> None:
    p = _params(granularity=granularity)
    h = torch.ones(3, 3, p.n_freq, p.num_rx, p.num_tx, dtype=torch.complex128)
    fields = _compute_attach_fields(p, [(range(3), h)], torch.zeros(3, 3), [])
    torch.testing.assert_close(fields["coupling_loss"], torch.zeros(3, 3, dtype=torch.float64))


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize(("granularity", "group_rbs"), [("prb", None), ("prbg", 4), ("prbg", 16)])
def test_gpu3gpp_coarse_output_uses_physical_midpoint_frequencies(
    granularity: str, group_rbs: int | None
) -> None:
    pytest.importorskip("gpu3gppchan")
    p = _params(granularity=granularity, rbs_per_prbg=group_rbs)
    bs = place_base_station_sites(p.num_tiers, p.isd)
    placement = place_user_equipment(p, bs, generator=make_generator(9))
    coarse = Gpu3gppChannel(p, "UMa").gen_drop(
        placement, bs, generator=make_generator(42), keep_channel=True
    )
    # Match the coarse converter's delay raster while evaluating every physical tone.
    dense_p = replace(
        p,
        freq_granularity="subcarrier",
        size_fft=3264,
        sampling_rate_mhz=97.92,
        subcarrier_inds=torch.arange(3264),
    )
    dense = Gpu3gppChannel(dense_p, "UMa").gen_drop(
        placement, bs, generator=make_generator(42), keep_channel=True
    )
    for coarse_h, dense_h in zip(coarse.H, dense.H, strict=True):
        expected = dense_h[:, p.subcarrier_inds - 416]
        error = torch.linalg.vector_norm(coarse_h - expected) / torch.linalg.vector_norm(expected)
        assert float(error) < 1e-5

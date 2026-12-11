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

"""Transmit real sounding on canonical panels without virtual antenna padding."""

import pytest
import torch

from aerial_lls.chest_model import CampaignConfig, run_campaign
from aerial_lls.chest_model.measurement import CampaignMeasurement
from aerial_lls.chest_model.srs import _physical_estimates, make_srs_case
from aerial_lls.common.antenna_arrays import canonical_bs_panel
from aerial_lls.srs.receiver_tables import derive_srs_receiver_tables
from aerial_lls.srs.transmitter import transmit_srs


def test_expanded_panel_results_preserve_geometry_and_plot(tmp_path):
    from aerial_lls.chest_model.results import read_result

    config = CampaignConfig(
        families=("srs",),
        drops=1,
        channel_model="awgn",
        bs_rx=(8,),
        cyclic_shifts=(1,),
        srs_estimators=("mmse",),
        snr_db=(0.0, 10.0),
    )
    paths = run_campaign(config, tmp_path, chunk_size=1)
    result = read_result(paths["json"])
    assert paths["png"].stat().st_size > 0
    assert paths["svg"].stat().st_size > 0
    profile = next(iter(result["profiles"].values()))[0]
    assert profile["rx_array"]["m"] * profile["rx_array"]["n"] * 2 == 8
    hashes = result["manifest"]["implementation_sha256"]
    assert "common/antenna_arrays.py" in hashes
    assert any("srs_rkhs_r2024a.b64" in name for name in hashes)


@pytest.mark.parametrize("ports", [8, 16, 32, 128, 256])
@pytest.mark.parametrize("estimator", ["mmse", "dft", "rkhs"])
def test_expanded_srs_panels_recover_physical_spatial_channel(ports, estimator):
    config = CampaignConfig(
        families=("srs",), drops=1, bs_rx=(ports,), srs_estimators=(estimator,)
    )
    case = make_srs_case(
        config, rx_antennas=ports, cyclic_shifts=1, estimator=estimator, slot=0
    )
    m, n = canonical_bs_panel(ports)
    vertical = torch.arange(m)[:, None, None]
    horizontal = torch.arange(n)[None, :, None]
    polarization = torch.arange(2)[None, None, :]
    phase = 0.11 * vertical + 0.07 * horizontal + 0.4 * polarization
    physical = torch.exp(1j * phase).reshape(ports)
    tx = transmit_srs(
        case.pdus[0], case.carrier, slot_index=0, device="cpu", dtype=torch.complex64
    )
    received = tx.grid[..., 0, None] * physical[None, None, :]
    output = _physical_estimates(
        case, received, estimator, derive_srs_receiver_tables()
    )[0]
    start = int(output.startValidPrg)
    estimate = output.HestPhysical[start : start + 68, :, 0]
    assert estimate.shape == (68, ports)
    expected = physical[None].expand_as(estimate)
    nmse = (estimate - expected).abs().square().sum() / expected.abs().square().sum()
    assert torch.isfinite(estimate).all()
    assert nmse < 0.02


def test_eager_campaign_does_not_mutate_cached_receiver_tables():
    table = derive_srs_receiver_tables()
    previous = getattr(table, "_chest_graph_owners", None)
    owners = {"another-plan": object()}
    table._chest_graph_owners = owners
    try:
        config = CampaignConfig(
            families=("srs",),
            channel_model="awgn",
            bs_rx=(4,),
            cyclic_shifts=(1,),
            snr_db=(20.0,),
            drops=1,
        )
        with CampaignMeasurement(config, config.groups()[0], "cpu") as measurement:
            rows, _ = measurement.evaluate(0)
        assert len(rows) == 3
        assert list(owners) == ["another-plan"]
        assert table._chest_graph_owners is owners
    finally:
        table._chest_graph_owners = previous

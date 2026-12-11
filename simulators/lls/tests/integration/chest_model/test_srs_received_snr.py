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

"""Received-SNR control uses actual per-UE sounding power without changing shape."""

from dataclasses import replace

import pytest
import torch

from aerial_lls.chest_model import CampaignConfig
from aerial_lls.chest_model.channels import prepare_srs_links, srs_frequency_response
from aerial_lls.chest_model.measurement import CampaignMeasurement
from aerial_lls.chest_model.srs import _slot_inputs, make_srs_case
from aerial_lls.srs.transmitter import transmit_srs


@pytest.mark.parametrize("shifts", [1, 4])
@pytest.mark.parametrize("snr_reference", ["received", "transmit"])
def test_native_uma_power_control_preserves_physical_shape(shifts, snr_reference):
    config = CampaignConfig(
        families=("srs",),
        drops=1,
        bs_rx=(4,),
        cyclic_shifts=(shifts,),
        snr_reference=snr_reference,
    )
    case = make_srs_case(
        config, rx_antennas=4, cyclic_shifts=shifts, estimator="mmse", slot=0
    )
    states, records = prepare_srs_links(config, 4, shifts, 0)
    clean, noise, channels, signal = _slot_inputs(
        config, case, states, 0, 0, records=records
    )
    desired = []
    for pdu, state, physical, record in zip(
        case.pdus, states, channels, records, strict=True
    ):
        tx = transmit_srs(
            pdu, case.carrier, slot_index=0, device="cpu", dtype=config.complex_dtype
        )
        indices = tx.frequencies[0]
        original = srs_frequency_response(config, case.carrier, state, 0, 4)
        scale = (
            original[:, 0, indices].abs().square().mean().rsqrt()
            if snr_reference == "received"
            else 1.0
        )
        torch.testing.assert_close(physical, original * scale, rtol=2e-6, atol=2e-6)
        power = physical[:, 0, indices].abs().square().mean()
        if snr_reference == "received":
            torch.testing.assert_close(
                power, torch.ones_like(power), rtol=2e-6, atol=2e-6
            )
        else:
            assert record["power_control"][0]["channel_scale"] == 1.0
        desired.append(float(power) * len(indices) * 4)
    assert signal == pytest.approx(sum(desired) / shifts, rel=2e-6)
    assert noise.abs().square().mean().item() == pytest.approx(1.0, abs=0.02)
    assert torch.isfinite(clean).all()


def test_noise_is_shared_across_snr_and_estimator_subsets_but_not_drops() -> None:
    config = CampaignConfig(families=("srs",), drops=1, bs_rx=(4,), cyclic_shifts=(1,))
    case = make_srs_case(
        config, rx_antennas=4, cyclic_shifts=1, estimator="mmse", slot=0
    )
    states, _ = prepare_srs_links(config, 4, 1, 0)
    full = _slot_inputs(config, case, states, 0, 0)
    subset_config = replace(config, snr_db=(12.0,), srs_estimators=("dft",))
    subset = _slot_inputs(subset_config, case, states, 0, 0)
    independent = _slot_inputs(config, case, states, 1, 0)
    assert torch.equal(full[0], subset[0])
    assert torch.equal(full[1], subset[1])
    assert not torch.equal(full[1], independent[1])


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_received_snr_graph_campaign_matches_eager_for_changed_drops() -> None:
    config = CampaignConfig(
        families=("srs",),
        bs_rx=(4,),
        cyclic_shifts=(1,),
        snr_db=(-6.0, 30.0),
        drops=2,
        bootstrap_replicates=20,
    )
    results = []
    for backend in ("eager", "graph"):
        selected = replace(config, estimator_backend=backend)
        with CampaignMeasurement(
            selected, selected.groups()[0], "cuda:0"
        ) as measurement:
            results.append([measurement.evaluate(drop)[0] for drop in range(2)])
    eager, graphed = results
    assert eager == graphed
    assert eager[0] != eager[1]
    for rows in graphed:
        assert len(rows) == 6
        for row in rows:
            assert row["received_pilot_power"] == pytest.approx(1.0, rel=2e-6)
            expected_noise = 10 ** (-row["snr_db"] / 10)
            assert row["measured_noise_power"] == pytest.approx(
                expected_noise, rel=0.05
            )
            assert row["pilot_sample_count"] == 272 * 3 * 4
            assert row["measurement_sample_count"] == 68 * 4

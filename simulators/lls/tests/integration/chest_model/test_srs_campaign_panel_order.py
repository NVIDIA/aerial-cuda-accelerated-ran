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

"""Canonical campaign samples must reach the corrected native receiver unchanged."""

from typing import Any

import pytest
import torch

from aerial_lls.chest_model import CampaignConfig, run_campaign, srs
from aerial_lls.chest_model.results import read_result
from aerial_lls.chest_model.srs import _physical_estimates, make_srs_case
from aerial_lls.common.antenna_arrays import canonical_bs_panel
from aerial_lls.srs.config import SrsCaseConfig
from aerial_lls.srs.cuphy_receiver import detect_srs_cuphy
from aerial_lls.srs.receiver_tables import derive_srs_receiver_tables
from aerial_lls.srs.transmitter import transmit_srs


@pytest.mark.parametrize("antennas", [16, 256])
def test_campaign_keeps_canonical_rectangular_panel_order(antennas: int) -> None:
    """A second adapter permutation would put the spatial bases on the wrong axes."""
    config = CampaignConfig(
        families=("srs",),
        drops=1,
        bs_rx=(antennas,),
        cyclic_shifts=(1,),
        srs_estimators=("rkhs",),
        device="cpu",
        precision="fp32",
    )
    case = make_srs_case(
        config, rx_antennas=antennas, cyclic_shifts=1, estimator="rkhs", slot=0
    )
    m, n = canonical_bs_panel(antennas)
    v = torch.arange(m)[:, None, None]
    h = torch.arange(n)[None, :, None]
    p = torch.arange(2)[None, None, :]
    channel = torch.exp(2j * torch.pi * (0.1 * v + 0.3 * h + 0.1 * p)).reshape(antennas)
    tx = transmit_srs(
        case.pdus[0], case.carrier, slot_index=0, device="cpu", dtype=torch.complex64
    )
    samples = tx.grid[..., 0, None] * channel + 0.1 * torch.randn(
        (3276, 14, antennas),
        dtype=torch.complex64,
        generator=torch.Generator().manual_seed(1777),
    )
    tables = derive_srs_receiver_tables()
    expected = detect_srs_cuphy(samples, case, tables)[0][0]
    actual = _physical_estimates(case, samples, "rkhs", tables)[0]
    for field in ("Hest", "HestPhysical"):
        torch.testing.assert_close(
            getattr(actual, field), getattr(expected, field), rtol=0, atol=0
        )


@pytest.mark.parametrize("antennas", [16, 256])
def test_campaign_entrypoint_preserves_rectangular_panel_order(
    antennas: int, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    config = CampaignConfig(
        families=("srs",),
        bs_rx=(antennas,),
        cyclic_shifts=(1,),
        srs_estimators=("rkhs",),
        drops=1,
        snr_db=(10.0,),
        bootstrap_replicates=32,
    )
    native_adapter = srs._physical_estimates
    comparisons = 0

    def compare_native(
        case: SrsCaseConfig,
        samples: torch.Tensor,
        estimator: str,
        tables: Any,
        owner: object | None = None,
    ) -> tuple[Any, ...]:
        nonlocal comparisons
        assert case.carrier.gnb_antennas == antennas
        assert samples.shape[-1] == antennas
        expected = detect_srs_cuphy(samples.clone(), case, tables)[0]
        actual = native_adapter(case, samples, estimator, tables, owner)
        assert len(actual) == len(expected) == 1
        for field in ("Hest", "HestPhysical"):
            torch.testing.assert_close(
                getattr(actual[0], field),
                getattr(expected[0], field),
                rtol=0,
                atol=0,
            )
        comparisons += 1
        return actual

    monkeypatch.setattr(srs, "_physical_estimates", compare_native)
    paths = run_campaign(config, tmp_path, chunk_size=1)
    result = read_result(paths["json"])
    rows = result["tables"][0]["points"][0]["per_drop"]
    assert comparisons >= 2  # Compare both clean and noisy campaign observations.
    assert len(rows) == 1 and rows[0]["drop"] == 0
    assert rows[0]["reference_energy"] > 0

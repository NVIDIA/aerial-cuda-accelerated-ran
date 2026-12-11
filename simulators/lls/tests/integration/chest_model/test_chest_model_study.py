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

"""The common campaign preserves paired inputs and linear energy aggregation."""

from dataclasses import replace

import pytest
import torch

from aerial_lls.chest_model.campaign import run_campaign
from aerial_lls.chest_model.config import CampaignConfig
from aerial_lls.chest_model.results import read_result


def _config(**changes):
    options = dict(
        families=("dmrs",),
        bs_rx=(4,),
        channel_model="awgn",
        layers=(1,),
        dmrs_estimators=("ms-mmse", "dft"),
        dmrs_patterns=((2,),),
        snr_db=(0.0, 6.0),
        resource_blocks=4,
        drops=1,
        slots_per_drop=1,
        precision="fp64",
        bootstrap_replicates=32,
    )
    options.update(changes)
    return CampaignConfig(**options)


def indexed_points(result):
    return {
        (
            table["coordinates"]["layers"],
            table["coordinates"]["estimator"],
            point["input_snr_db"],
        ): point
        for table in result["tables"]
        for point in table["points"]
    }


def test_real_awgn_points_are_invariant_to_estimator_and_snr_order_or_subset(tmp_path):
    config = _config()
    before = torch.random.get_rng_state().clone()
    first = read_result(run_campaign(config, tmp_path / "full")["json"])
    second = read_result(
        run_campaign(
            replace(config, dmrs_estimators=("dft",), snr_db=(6.0,)),
            tmp_path / "subset",
        )["json"]
    )
    assert indexed_points(first)[1, "dft", 6.0] == indexed_points(second)[1, "dft", 6.0]
    group = config.groups()[0].name
    assert (
        first["channel_drops"][group][0]["channel"]
        == second["channel_drops"][group][0]["channel"]
    )
    assert torch.equal(before, torch.random.get_rng_state())
    assert (
        first["manifest"]["channel_time_sampling"]
        == "CFR at CP-aware useful OFDM symbol centers"
    )
    assert indexed_points(first)[1, "dft", 6.0]["drop_count"] == 1


def test_two_unequal_drops_sum_energy_before_db(tmp_path, monkeypatch):
    from aerial_lls.chest_model.measurement import CampaignMeasurement

    original = CampaignMeasurement.evaluate

    def controlled_energies(self, drop):
        rows, metadata = original(self, drop)
        for row in rows:
            row["error_energy"] = (1.0, 9.0)[drop]
            row["reference_energy"] = (1.0, 99.0)[drop]
        return rows, metadata

    monkeypatch.setattr(CampaignMeasurement, "evaluate", controlled_energies)
    config = _config(dmrs_estimators=("dft",), snr_db=(0.0,), drops=2)
    result = read_result(run_campaign(config, tmp_path, chunk_size=1)["json"])
    point = result["tables"][0]["points"][0]
    assert point["error_energy"] == 10.0
    assert point["reference_energy"] == 100.0
    assert point["statistics"]["aggregate_nmse_db"] == pytest.approx(-10.0)
    assert point["drop_count"] == 2
    assert len(point["per_drop"]) == 2
    assert point["pilot_sample_count"] == sum(
        row["pilot_sample_count"] for row in point["per_drop"]
    )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("channel", ["uma-los", "tdl-a"])
def test_bounded_gpu_all_estimators_and_both_layer_counts(tmp_path, channel):
    config = _config(
        channel_model=channel,
        layers=(1, 2),
        dmrs_estimators=("ms-mmse", "dft", "rkhs"),
        snr_db=(0.0,),
        device="cuda:0",
    )
    result = read_result(run_campaign(config, tmp_path, devices=("cuda:0",))["json"])
    points = list(indexed_points(result).values())
    assert len(points) == 6
    assert all(
        row["reference_energy"] > 0 and row["error_energy"] >= 0 for row in points
    )

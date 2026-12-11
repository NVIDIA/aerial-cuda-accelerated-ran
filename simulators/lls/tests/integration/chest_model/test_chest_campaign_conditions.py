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

"""Condition identities must match the channel actually generated for each path."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from aerial_lls.chest_model.channels import prepare_srs_links
from aerial_lls.chest_model.config import CampaignConfig
from aerial_lls.chest_model.measurement import CampaignMeasurement
from aerial_lls.chest_model.srs import srs_profile


@pytest.mark.parametrize(
    "channel,outdoor,los",
    [("uma-nlos", True, False), ("uma-los", True, True), ("uma-o2i", False, False)],
)
def test_srs_conditions_match_realized_link_and_profile(
    channel: str, outdoor: bool, los: bool
) -> None:
    config = CampaignConfig(families=("srs",), channel_model=channel, bs_rx=(4,))
    states, rows = prepare_srs_links(config, 4, 1, 0)
    state = states[0]
    assert state is not None
    assert state.config.outdoor is outdoor
    assert state.link.losInd is los
    assert state.config.ue_xyz_m[2] == 1.5
    fixed = srs_profile(config, 4, 1)[1]["uma_fixed_configuration"]
    assert fixed["outdoor"] is outdoor
    assert fixed["los"] is los
    assert rows[0]["config"]["outdoor"] is outdoor
    assert rows[0]["config"]["los"] is los


@pytest.mark.parametrize(
    "channel,outdoor,los",
    [("uma-nlos", True, False), ("uma-los", True, True), ("uma-o2i", False, False)],
)
@pytest.mark.parametrize(
    "family,bs",
    [
        ("srs", 4),
        ("srs", 8),
        ("dmrs", 4),
        ("dmrs", 8),
        ("csirs", 4),
        ("csirs", 64),
    ],
)
def test_campaign_conditions_control_every_physical_family(
    channel: str, outdoor: bool, los: bool, family: str, bs: int
) -> None:
    config = CampaignConfig(
        channel_model=channel,
        families=(family,),
        bs_rx=(bs,),
        ue_rx=(2,),
        csirs_bs_tx=(bs,) if family == "csirs" else (4,),
        layers=(1,),
        cyclic_shifts=(1,),
        srs_estimators=("mmse",),
        dmrs_estimators=("ms-mmse",),
        dmrs_patterns=((2, 11),),
        drops=1,
        snr_db=(10.0,),
        bootstrap_replicates=32,
        resource_blocks=272 if family == "srs" else 4,
    )
    manifest = config.manifest()
    assert manifest["outdoor"] is outdoor
    assert manifest["condition_profile"] == channel
    assert manifest["condition"] == channel.removeprefix("uma-")
    assert manifest["ue_height_m"] == 1.5
    assert manifest["building_penetration_loss"] == 0
    assert manifest["configuration"]["channel_model"] == channel
    with CampaignMeasurement(config, config.groups()[0], "cpu") as measurement:
        rows, metadata = measurement.evaluate(0)
        assert rows and all(
            row["received_pilot_power"] == pytest.approx(1.0, abs=1e-5) for row in rows
        )
        links = metadata["links"] if family == "srs" else [metadata["channel"]]
        for link in links:
            physical = link.get("config", link.get("physical_config", link))
            assert physical["outdoor"] is outdoor
            assert physical["los"] is los
            assert physical["ue_xyz_m"][2] == 1.5


@pytest.mark.parametrize("invalid", ["uma-indoor-los", "uma-unknown"])
def test_unsupported_condition_cannot_be_mislabeled_as_a_measured_curve(
    invalid: str,
) -> None:
    with pytest.raises(ValueError):
        CampaignConfig(channel_model=invalid)
    with pytest.raises(ValueError):
        CampaignConfig(families=("srs",), channel_model=invalid)


@pytest.mark.parametrize("channel", ["uma-los", "uma-o2i"])
def test_saved_srs_condition_checks_realization_flags(
    channel: str, tmp_path: Path
) -> None:
    from copy import deepcopy

    from aerial_lls.chest_model import read_result, run_campaign
    from aerial_lls.chest_model.results import validate_result

    config = CampaignConfig(
        families=("srs",),
        channel_model=channel,
        bs_rx=(4,),
        cyclic_shifts=(1,),
        srs_estimators=("mmse",),
        snr_db=(10.0,),
        drops=2,
        bootstrap_replicates=32,
    )
    result = read_result(run_campaign(config, tmp_path)["json"])
    validate_result(result)
    invalid = deepcopy(result)
    invalid["channel_drops"]["srs-4-1"][0]["links"][0]["config"]["outdoor"] = not (
        channel != "uma-o2i"
    )
    with pytest.raises(ValueError):
        validate_result(invalid)


def test_o2i_fixed_height_keeps_the_requested_reference_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import aerial_lls.channel.uma.wheel as wheel
    from aerial_lls.channel.uma import UmaConfig, sample_uma
    from aerial_lls.chest_model import channels
    from aerial_lls.chest_model.dmrs import physical

    requests = []

    def reference(uma: UmaConfig, **kwargs: Any) -> SimpleNamespace:
        requests.append(uma)
        assert uma.ue_xyz_m[2] == 1.5
        assert uma.outdoor is False and uma.los is False
        return SimpleNamespace(
            realization=sample_uma(uma, seed=17),
            cfr=torch.ones((4, 1, uma.fft_size, 14), dtype=torch.complex128),
        )

    monkeypatch.setattr(wheel, "sample_uma_reference", reference)
    monkeypatch.setattr(channels, "_wheel_identity", lambda: {"version": "synthetic"})
    config = CampaignConfig(
        families=("dmrs",),
        channel_model="uma-o2i",
        backend="gpu3gppchan",
        bs_rx=(4,),
        layers=(1,),
        drops=1,
        resource_blocks=4,
    )
    response, metadata = physical(config, 4, 1, 0)
    assert metadata["backend"] == "gpu3gppchan"
    assert len(requests) == 1
    assert metadata["ue_xyz_m"][2] == 1.5
    assert response.shape == (4, 1, 3276, 14)


def test_mixed_uma_manifest_does_not_claim_a_fixed_ue_height() -> None:
    from aerial_lls.chest_model.channels import _base_metadata, _uma_configuration

    config = CampaignConfig(
        families=("dmrs",),
        channel_model="uma",
        bs_rx=(4,),
        layers=(1,),
        drops=30,
        resource_blocks=4,
    )
    metadata = _base_metadata(config, "uma", 1, 1)
    realized, _ = _uma_configuration(config, "uma", 1, metadata, full_grid=True)
    assert realized.outdoor is False
    assert realized.ue_xyz_m[2] == 7.5
    assert config.manifest()["ue_height_m"] is None


@pytest.mark.parametrize("full_grid", [False, True])
def test_o2i_profile_height_does_not_depend_on_grid_size(full_grid: bool) -> None:
    from aerial_lls.chest_model.channels import _base_metadata, _uma_configuration

    config = CampaignConfig(
        families=("dmrs",),
        channel_model="uma-o2i",
        bs_rx=(4,),
        layers=(1,),
        drops=3,
        resource_blocks=4,
    )
    metadata = _base_metadata(config, "uma-o2i", 1, 2)
    realized, _ = _uma_configuration(
        config, "uma-o2i", 1, metadata, full_grid=full_grid
    )
    assert realized.ue_xyz_m[2] == 1.5
    assert realized.outdoor is False and realized.los is False


def test_o2i_archive_requires_fixed_height_without_expanded_config(
    tmp_path: Path,
) -> None:
    from aerial_lls.chest_model import read_result, run_campaign
    from aerial_lls.chest_model.artifacts import atomic_json

    config = CampaignConfig(
        families=("dmrs",),
        channel_model="uma-o2i",
        bs_rx=(4,),
        layers=(1,),
        drops=3,
        snr_db=(10.0,),
        dmrs_estimators=("ms-mmse",),
        dmrs_patterns=((2, 11),),
        resource_blocks=4,
        bootstrap_replicates=32,
    )
    result = read_result(run_campaign(config, tmp_path / "new")["json"])
    result["channel_drops"]["ul-4-1"][2]["channel"]["ue_xyz_m"][2] = 4.5
    source = tmp_path / "invalid-height.json"
    atomic_json(source, result)
    with pytest.raises(ValueError, match="DMRS UE height"):
        read_result(source)

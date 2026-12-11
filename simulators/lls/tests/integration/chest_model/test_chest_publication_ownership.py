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

"""Campaign execution and saved-result writers share publication ownership."""

import json
from pathlib import Path

import pytest

from aerial_lls.chest_model.artifacts import publication_reservation, write_results
from aerial_lls.chest_model.campaign import run_campaign
from aerial_lls.chest_model.cli import _parser
from aerial_lls.chest_model.config import CampaignConfig
from aerial_lls.common.antenna_arrays import BS_PANEL_PORTS

from ._fixtures import make_srs_archive


def _campaign() -> CampaignConfig:
    return CampaignConfig(
        families=("dmrs",),
        bs_rx=(4,),
        channel_model="awgn",
        layers=(1,),
        dmrs_estimators=("dft",),
        dmrs_patterns=((2,),),
        resource_blocks=4,
        drops=1,
        snr_db=(0.0,),
        bootstrap_replicates=32,
    )


@pytest.mark.parametrize("overwrite", [False, True])
def test_campaign_excludes_common_artifact_writer(
    tmp_path: Path, overwrite: bool
) -> None:
    _, _, competing_result = make_srs_archive()
    attempted = False

    def during_measurement(_message: str) -> None:
        nonlocal attempted
        attempted = True
        with pytest.raises(FileExistsError, match="publication"):
            write_results(competing_result, tmp_path, overwrite=overwrite)

    paths = run_campaign(
        _campaign(),
        tmp_path,
        devices=("cpu",),
        chunk_size=1,
        progress=during_measurement,
    )
    assert attempted
    assert json.loads(paths["json"].read_text())["manifest"]["curve_count"] == 1
    assert not (tmp_path / ".chest-publication.lock").exists()
    assert not (tmp_path / ".campaign.lock").exists()


def test_campaign_respects_existing_publication_owner(tmp_path: Path) -> None:
    with publication_reservation(tmp_path):
        with pytest.raises(FileExistsError, match="publication"):
            run_campaign(_campaign(), tmp_path, devices=("cpu",), chunk_size=1)


@pytest.mark.parametrize("antennas", BS_PANEL_PORTS)
def test_common_cli_accepts_every_supported_srs_receive_panel(antennas: int) -> None:
    args = _parser().parse_args(
        ["--output-dir", "unused", "--families", "srs", "--bs-rx", str(antennas)]
    )
    assert args.bs_rx == [antennas]
    config = CampaignConfig(families=("srs",), bs_rx=tuple(args.bs_rx))
    assert {group.rx for group in config.groups()} == {antennas}

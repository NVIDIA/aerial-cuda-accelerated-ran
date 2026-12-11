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

"""Fresh synthetic archives shared by integrity, CLI and publication tests."""

import json
from typing import Any

from aerial_lls.chest_model import artifacts, results
from aerial_lls.chest_model.channels import prepare_srs_links
from aerial_lls.chest_model.config import CampaignConfig, canonical
from aerial_lls.chest_model.srs import srs_profile


def make_srs_archive(
    *,
    drops: int = 3,
    zero: bool = False,
    summary: bool = False,
) -> tuple[CampaignConfig, list[dict[str, Any]], dict[str, Any]]:
    """Build fresh portable metadata around independent, unequal energy pairs.

    Energies are authored inputs; numerical golden expectations stay in the
    tests. The native channel setup supplies valid physical metadata.
    """
    config = CampaignConfig(
        families=("srs",),
        bs_rx=(4,),
        cyclic_shifts=(1,),
        srs_estimators=("mmse",),
        snr_db=(0.0,),
        drops=drops,
        bootstrap_replicates=32,
        channel_model="uma-nlos",
    )
    group = config.groups()[0]
    key = canonical(group.coordinates(config)[0])
    profile_id, profile = srs_profile(config, 4, 1)
    rows, metadata = [], []
    for drop, (error, reference) in enumerate(
        ((1.0, 1.0), (6.0, 2.0), (9.0, 3.0))[:drops]
    ):
        rows.append(
            dict(
                key=key,
                snr_db=0.0,
                drop=drop,
                error_energy=0.0 if zero else error,
                reference_energy=reference,
                clean_nmse_linear=0.0,
                received_pilot_power=1.0,
                pilot_sample_count=3264,
                measurement_sample_count=272,
                measured_noise_power=1.0,
            )
        )
        _, links = prepare_srs_links(config, 4, 1, drop)
        for link in links:
            link["power_control"] = [
                dict(
                    slot=0,
                    sounding_power_before=1.0,
                    channel_scale=1.0,
                    sounding_power_after=1.0,
                )
            ]
        metadata.append(dict(drop=drop, links=links))
    manifest = dict(
        config.manifest(),
        implementation_sha256={"producer.py": "a" * 64},
        runtime=dict(
            python="3.12", torch="archive", numpy="archive", device_type="cpu"
        ),
        checkpoint_chunk_drops=1,
    )
    manifest["identity"] = artifacts.digest(manifest)
    result = dict(
        manifest=manifest,
        tables=results.aggregate_group(rows, config),
        profiles={group.name: [profile]},
        channel_drops={group.name: metadata},
    )
    if summary:
        result.pop("channel_drops")
        result["summary_only"] = True
        for table in result["tables"]:
            for point in table["points"]:
                point.pop("per_drop")
    return config, rows, json.loads(json.dumps(result))

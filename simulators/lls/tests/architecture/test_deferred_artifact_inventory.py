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

"""Stable path, ordering and omission contracts of deferred artifact plans."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from aerial_lls.artifacts.simulation import request_artifact_inventory
from aerial_lls.runtime import ArtifactKind, ArtifactOmission, DeferredArtifactRequest
from aerial_lls.runtime.artifact_value import CapturedH5Artifact


def test_inventory_preserves_yaml_before_fapi_and_deduplicates_stably(
    tmp_path: Path,
) -> None:
    snapshot = SimpleNamespace(
        gen_tv=SimpleNamespace(
            TVname="TV_cuphy_3001_gNB_s0",
            tvDirName="vectors",
            FAPIyaml=1,
        ),
        node="gNB",
        slot_index=0,
    )
    captured = CapturedH5Artifact(Path("TVnr_3001_UE_CUPHY_s0.h5"), b"payload")
    omissions = (ArtifactOmission(ArtifactKind.GNB_CUPHY, "not requested"),)
    inventory = request_artifact_inventory(
        "pdsch",
        3001,
        (DeferredArtifactRequest("runsim.fapi", (snapshot,)), captured, captured),
        configuration_path=Path("configuration.yaml"),
        output_root=tmp_path,
        omissions=omissions,
    )
    assert [(item.kind, item.path) for item in inventory.declarations] == [
        (ArtifactKind.CONFIGURATION, Path("configuration.yaml")),
        (ArtifactKind.CONFIGURATION, tmp_path / "vectors/TV_fapi_3001_gNB_s0.yaml"),
        (ArtifactKind.FAPI, tmp_path / "vectors/TV_fapi_3001_gNB_s0.h5"),
        (ArtifactKind.UE_CUPHY, tmp_path / "TVnr_3001_UE_CUPHY_s0.h5"),
    ]
    assert inventory.omissions == omissions


@pytest.mark.parametrize(
    "kind,arguments,expected_kind,expected_path",
    [
        (
            "pdsch.ue",
            (SimpleNamespace(tvDirName="vectors", TVname="downlink"),),
            ArtifactKind.UE_CUPHY,
            "vectors/downlink.h5",
        ),
        (
            "runsim.signal_ue",
            (Path("upstream.h5"),),
            ArtifactKind.UE_CUPHY,
            "upstream.h5",
        ),
        (
            "runsim.signal_gnb",
            (Path("downstream.h5"),),
            ArtifactKind.GNB_CUPHY,
            "downstream.h5",
        ),
        ("ssb.ue", (Path("vectors"), "ssb"), ArtifactKind.UE_CUPHY, "vectors/ssb.h5"),
        ("ssb.gnb", (Path("vectors"), "ssb"), ArtifactKind.GNB_CUPHY, "vectors/ssb.h5"),
    ],
)
def test_inventory_resolves_supported_request_paths(
    tmp_path: Path,
    kind,
    arguments,
    expected_kind,
    expected_path,
) -> None:
    inventory = request_artifact_inventory(
        "test",
        1,
        (DeferredArtifactRequest(kind, arguments),),
        output_root=tmp_path,
    )
    assert [(item.kind, item.path) for item in inventory.declarations] == [
        (expected_kind, tmp_path / expected_path),
    ]
    assert {item.kind for item in inventory.omissions} == set(ArtifactKind) - {
        expected_kind
    }


def test_inventory_rejects_repeated_path_with_different_semantic_kind() -> None:
    requests = (
        DeferredArtifactRequest("test.ue", (Path("vectors"), "shared")),
        DeferredArtifactRequest("test.gnb", (Path("vectors"), "shared")),
    )
    with pytest.raises(
        ValueError, match="repeated artifact path changes semantic kind"
    ):
        request_artifact_inventory("test", 1, requests)


def test_inventory_rejects_request_without_path_identity() -> None:
    with pytest.raises(ValueError, match="no path identity"):
        request_artifact_inventory(
            "test", 1, (DeferredArtifactRequest("test.gnb", ()),)
        )

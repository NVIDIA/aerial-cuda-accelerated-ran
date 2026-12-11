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

"""Fail-closed release inventory tests."""

from __future__ import annotations

from pathlib import Path

from aerial_lls.validation.acceptance_manifest import (
    AcceptanceArtifact,
    AcceptanceManifest,
    inventory_digest,
    load_level1_acceptance_manifest,
    validate_acceptance_inventory,
)


def _manifest(*paths: str) -> AcceptanceManifest:
    artifacts = tuple(
        AcceptanceArtifact(
            path,
            "hdf5-semantic" if path.endswith(".h5") else "yaml-semantic",
        )
        for path in sorted(paths)
    )
    return AcceptanceManifest(
        schema="lls.acceptance-manifest.v1",
        version=1,
        level=1,
        profile="test",
        source_revision="synthetic",
        inventory_sha256=inventory_digest(artifacts),
        artifacts=artifacts,
        channel_cases={"synthetic": (1,)},
        compliance_dispositions={"synthetic": "pass-required"},
    )


def test_packaged_level1_inventory_is_complete_and_versioned() -> None:
    manifest = load_level1_acceptance_manifest()
    assert manifest.level == 1
    # 12,571 generated payloads plus the three RUNSIM root templates.
    assert len(manifest.artifacts) == 12574
    assert sum(map(len, manifest.channel_cases.values())) == 2747
    assert len(manifest.channel_cases) == 11
    assert manifest.inventory_sha256 == inventory_digest(manifest.artifacts)
    assert manifest.compliance_dispositions["dlmix"] == "not-applicable"


def test_inventory_rejects_when_both_compared_directories_shrink(
    tmp_path: Path,
) -> None:
    manifest = _manifest(
        "cfg_template.yaml", "GPU_test_input/TVnr_0001_gNB_CUPHY_s0p0.h5"
    )
    reference = tmp_path / "reference"
    candidate = tmp_path / "candidate"
    for root in (reference, candidate):
        (root / "GPU_test_input").mkdir(parents=True)
        (root / "cfg_template.yaml").write_text("{}", encoding="utf-8")
    assert [
        issue.kind for issue in validate_acceptance_inventory(reference, manifest)
    ] == ["missing"]
    assert [
        issue.kind
        for issue in validate_acceptance_inventory(
            candidate / "GPU_test_input", manifest
        )
    ] == ["missing"]


def test_inventory_rejects_unexpected_artifacts(tmp_path: Path) -> None:
    manifest = _manifest("GPU_test_input/expected.h5")
    artifact_root = tmp_path / "GPU_test_input"
    artifact_root.mkdir()
    (artifact_root / "expected.h5").write_bytes(b"expected")
    (artifact_root / "extra.yaml").write_text("{}", encoding="utf-8")
    issues = validate_acceptance_inventory(artifact_root, manifest)
    assert [(issue.kind, issue.detail) for issue in issues] == [
        ("unexpected", "GPU_test_input/extra.yaml")
    ]


def test_inventory_ignores_campaign_root_source_configurations(
    tmp_path: Path,
) -> None:
    manifest = _manifest("cfg_template.yaml", "GPU_test_input/expected.h5")
    artifact_root = tmp_path / "GPU_test_input"
    artifact_root.mkdir()
    (artifact_root / "expected.h5").write_bytes(b"expected")
    (tmp_path / "cfg_template.yaml").write_text("{}", encoding="utf-8")
    (tmp_path / "matlab_source_case.yaml").write_text("{}", encoding="utf-8")

    assert validate_acceptance_inventory(tmp_path, manifest) == ()

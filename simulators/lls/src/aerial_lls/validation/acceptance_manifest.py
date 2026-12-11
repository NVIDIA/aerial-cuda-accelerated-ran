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

"""Fail-closed campaign inventories independent of compared output trees."""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from aerial_lls.package_data import read_binary_resource

LEVEL1_MANIFEST_RESOURCE = "data/manifests/assurance/level1_acceptance_manifest.json.gz"
SUPPORTED_ARTIFACT_POLICIES = frozenset({"hdf5-semantic", "yaml-semantic"})


@dataclass(frozen=True, slots=True)
class AcceptanceArtifact:
    path: str
    policy: str


@dataclass(frozen=True, slots=True)
class AcceptanceManifest:
    schema: str
    version: int
    level: int
    profile: str
    source_revision: str
    inventory_sha256: str
    artifacts: tuple[AcceptanceArtifact, ...]
    channel_cases: Mapping[str, tuple[int, ...]]
    compliance_dispositions: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class AcceptanceInventoryIssue:
    root: Path
    kind: str
    detail: str


def inventory_digest(artifacts: tuple[AcceptanceArtifact, ...]) -> str:
    payload = "".join(
        f"{artifact.path}\0{artifact.policy}\n" for artifact in artifacts
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _parse_manifest(payload: object) -> AcceptanceManifest:
    if not isinstance(payload, dict):
        raise ValueError("acceptance manifest root must be an object")
    artifacts = tuple(
        AcceptanceArtifact(str(value["path"]), str(value["policy"]))
        for value in payload.get("artifacts", ())
    )
    paths = tuple(artifact.path for artifact in artifacts)
    if not artifacts or len(paths) != len(set(paths)):
        raise ValueError("acceptance artifact inventory must be non-empty and unique")
    if paths != tuple(sorted(paths)):
        raise ValueError("acceptance artifact inventory must be sorted")
    unsupported = sorted(
        {artifact.policy for artifact in artifacts} - SUPPORTED_ARTIFACT_POLICIES
    )
    if unsupported:
        raise ValueError(f"unsupported acceptance policies: {unsupported}")
    channel_cases = {
        str(channel): tuple(int(case) for case in cases)
        for channel, cases in payload.get("channel_cases", {}).items()
    }
    for channel, cases in channel_cases.items():
        if not cases or len(cases) != len(set(cases)):
            raise ValueError(f"{channel} case inventory must be non-empty and unique")
    manifest = AcceptanceManifest(
        schema=str(payload.get("schema", "")),
        version=int(payload.get("version", 0)),
        level=int(payload.get("level", 0)),
        profile=str(payload.get("profile", "")),
        source_revision=str(payload.get("source_revision", "")),
        inventory_sha256=str(payload.get("inventory_sha256", "")),
        artifacts=artifacts,
        channel_cases=channel_cases,
        compliance_dispositions={
            str(channel): str(disposition)
            for channel, disposition in payload.get(
                "compliance_dispositions", {}
            ).items()
        },
    )
    if manifest.schema != "lls.acceptance-manifest.v1":
        raise ValueError(f"unsupported acceptance schema {manifest.schema!r}")
    if manifest.version != 1 or manifest.level != 1:
        raise ValueError("only the version-1 Level-1 acceptance manifest is supported")
    if inventory_digest(artifacts) != manifest.inventory_sha256:
        raise ValueError("acceptance manifest inventory digest mismatch")
    return manifest


def load_level1_acceptance_manifest() -> AcceptanceManifest:
    return _parse_manifest(
        json.loads(
            gzip.decompress(read_binary_resource("level1_acceptance_manifest.json.gz"))
        )
    )


def campaign_root(path: Path) -> Path:
    """Accept either a runRegression workdir or its GPU_test_input directory."""

    path = path.resolve()
    return path.parent if path.name == "GPU_test_input" else path


def actual_artifact_paths(
    path: Path,
    *,
    declared_root_artifacts: frozenset[str] = frozenset(),
) -> frozenset[str]:
    """Inventory generated TVs without treating campaign inputs as outputs.

    Channel artifacts live below ``GPU_test_input``. RUNSIM additionally emits
    a small number of campaign-root templates, which are included only when the
    acceptance manifest declares them. Other root YAML files are MATLAB source
    configurations and are not generated TV artifacts.
    """

    root = campaign_root(path)
    artifact_root = root / "GPU_test_input"
    paths = {
        candidate.relative_to(root).as_posix()
        for candidate in artifact_root.rglob("*")
        if candidate.is_file() and candidate.suffix in {".h5", ".yaml"}
    }
    paths.update(name for name in declared_root_artifacts if (root / name).is_file())
    return frozenset(paths)


def validate_acceptance_inventory(
    path: Path,
    manifest: AcceptanceManifest,
) -> tuple[AcceptanceInventoryIssue, ...]:
    root = campaign_root(path)
    expected = frozenset(artifact.path for artifact in manifest.artifacts)
    declared_root_artifacts = frozenset(
        name for name in expected if not name.startswith("GPU_test_input/")
    )
    actual = actual_artifact_paths(
        root, declared_root_artifacts=declared_root_artifacts
    )
    issues = [
        AcceptanceInventoryIssue(root, "missing", name)
        for name in sorted(expected - actual)
    ]
    issues.extend(
        AcceptanceInventoryIssue(root, "unexpected", name)
        for name in sorted(actual - expected)
    )
    return tuple(issues)


__all__ = [
    "AcceptanceArtifact",
    "AcceptanceInventoryIssue",
    "AcceptanceManifest",
    "LEVEL1_MANIFEST_RESOURCE",
    "actual_artifact_paths",
    "campaign_root",
    "inventory_digest",
    "load_level1_acceptance_manifest",
    "validate_acceptance_inventory",
]

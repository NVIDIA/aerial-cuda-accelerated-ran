#!/usr/bin/env python3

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

"""Freeze a validated Level-1 acceptance inventory."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import subprocess
from pathlib import Path

from aerial_lls.bfw import gentv_case_ids as bfw_case_ids
from aerial_lls.catalogs.mixed_downlink import compact_dlmix_case_ids
from aerial_lls.catalogs.mixed_uplink import compact_ulmix_case_ids
from aerial_lls.csirs import config_case_ids as csirs_case_ids
from aerial_lls.pdcch import config_case_ids as pdcch_case_ids
from aerial_lls.pdsch import config_case_ids as pdsch_case_ids
from aerial_lls.prach import gentv_case_ids as prach_case_ids
from aerial_lls.pucch import gentv_case_ids as pucch_case_ids
from aerial_lls.pusch.gentv_catalog import completed_gentv_case_ids as pusch_case_ids
from aerial_lls.srs import gentv_case_ids as srs_case_ids
from aerial_lls.ssb import config_case_ids as ssb_case_ids
from aerial_lls.validation.acceptance_manifest import (
    AcceptanceArtifact,
    inventory_digest,
)


def _source_revision(project_root: Path) -> str:
    return subprocess.run(
        ("git", "rev-parse", "HEAD"),
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _artifacts(root: Path) -> tuple[AcceptanceArtifact, ...]:
    # A runRegression work directory also contains YAML source inputs copied
    # for RUNSIM.  They are not generated TV artifacts.  Mirror the runtime
    # validator's campaign boundary: all YAML/HDF5 below GPU_test_input plus
    # the three generated RUNSIM templates at the campaign root.
    artifact_root = root / "GPU_test_input"
    if artifact_root.is_dir():
        candidates = list(artifact_root.rglob("*"))
        candidates.extend(
            root / name
            for name in (
                "cfg_template.yaml",
                "cfg_template_DL.yaml",
                "cfg_template_UL.yaml",
            )
            if (root / name).is_file()
        )
    else:
        candidates = list(root.rglob("*"))
    return tuple(
        AcceptanceArtifact(
            path.relative_to(root).as_posix(),
            "hdf5-semantic" if path.suffix == ".h5" else "yaml-semantic",
        )
        for path in sorted(candidates)
        if path.is_file() and path.suffix in {".h5", ".yaml"}
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--reference-implementation",
        default="MATLAB",
        help="implementation that produced reference_root (default: MATLAB)",
    )
    args = parser.parse_args()
    root = args.reference_root.resolve()
    artifacts = _artifacts(root)
    if not artifacts:
        parser.error("reference root contains no YAML/HDF5 artifacts")
    project_root = Path(__file__).resolve().parents[1]
    channel_cases = {
        "ssb": tuple(ssb_case_ids()),
        "pdcch": tuple(pdcch_case_ids()),
        "pdsch": tuple(pdsch_case_ids()),
        "csirs": tuple(csirs_case_ids()),
        "dlmix": compact_dlmix_case_ids(),
        "prach": tuple(prach_case_ids()),
        "pucch": tuple(pucch_case_ids()),
        "pusch": tuple(pusch_case_ids()),
        "srs": tuple(srs_case_ids()),
        "ulmix": compact_ulmix_case_ids(),
        "bfw": tuple(bfw_case_ids()),
    }
    payload = {
        "schema": "lls.acceptance-manifest.v1",
        "version": 1,
        "level": 1,
        "profile": "coverage_profile(1)",
        "source_revision": _source_revision(project_root),
        "reference": {
            "implementation": args.reference_implementation,
            "artifact_count": len(artifacts),
            "artifact_path_sha256": hashlib.sha256(
                "\n".join(value.path for value in artifacts).encode("utf-8")
            ).hexdigest(),
        },
        "inventory_sha256": inventory_digest(artifacts),
        "channel_cases": channel_cases,
        "compliance_dispositions": {
            "runsim": "not-applicable",
            "ssb": "pass-required",
            "pdcch": "pass-required",
            "pdsch": "pass-required",
            "csirs": "pass-required",
            "dlmix": "not-applicable",
            "prach": "pass-required",
            "pucch": "pass-required",
            "pusch": "pass-required",
            "srs": "pass-required",
            "ulmix": "not-applicable",
            "bfw": "pass-required-aerial_lls",
        },
        "artifacts": [
            {"path": value.path, "policy": value.policy} for value in artifacts
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    with args.output.open("wb") as stream:
        with gzip.GzipFile(
            filename="", fileobj=stream, mode="wb", mtime=0
        ) as compressed:
            compressed.write(encoded)
    print(
        f"wrote {args.output} with {len(artifacts)} artifacts and "
        f"{sum(len(value) for value in channel_cases.values())} cases"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

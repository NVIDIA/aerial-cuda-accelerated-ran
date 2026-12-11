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

"""Export and verify the immutable aerial_lls TC7201 semantic oracle."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from aerial_lls.validation.semantic import SemanticManifest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "tests/fixtures/case_manifests/tc7201_semantic_manifest.json"
DEFAULT_INVENTORY = ROOT / "tests/fixtures/tc7201/tc7201_oracle_h5_inventory.json"
DEFAULT_TRACE_MANIFEST = (
    ROOT / "tests/fixtures/tc7201/tc7201_lls_tx_trace_manifest.json"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inventory_hashes(document: dict[str, Any]) -> set[str]:
    return {
        str(dataset["sha256"])
        for artifact in document["artifacts"]
        for dataset in artifact["datasets"]
    }


def _verify_trace(trace_manifest: dict[str, Any], root: Path) -> set[str]:
    archive = root / str(trace_manifest["archive"]["path"])
    expected_archive_hash = str(trace_manifest["archive"]["sha256"])
    if _sha256(archive) != expected_archive_hash:
        raise RuntimeError(f"TC7201 trace archive digest mismatch: {archive}")
    hashes: set[str] = set()
    with np.load(archive, allow_pickle=False) as values:
        for record in trace_manifest["tensors"]:
            key = str(record["archive_key"])
            value = values[key]
            digest = hashlib.sha256(value.tobytes()).hexdigest()
            if digest != record["content_sha256"]:
                raise RuntimeError(f"TC7201 trace tensor digest mismatch: {key}")
            if (
                list(value.shape) != record["shape"]
                or str(value.dtype) != record["dtype"]
            ):
                raise RuntimeError(f"TC7201 trace tensor metadata mismatch: {key}")
            hashes.add(digest)
    return hashes


def export_manifest(
    manifest_path: Path,
    inventory_path: Path,
    trace_manifest_path: Path,
) -> dict[str, Any]:
    """Return the canonical manifest after checking every owned fixture link."""

    document = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = SemanticManifest.from_dict(document)
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    trace_manifest = json.loads(trace_manifest_path.read_text(encoding="utf-8"))
    metadata = manifest.metadata
    if _sha256(inventory_path) != metadata["oracle_inventory_sha256"]:
        raise RuntimeError("TC7201 HDF5 inventory digest does not match the manifest")
    if _sha256(trace_manifest_path) != metadata["tx_trace_manifest_sha256"]:
        raise RuntimeError("TC7201 trace manifest digest does not match the manifest")
    if str(trace_manifest["archive"]["sha256"]) != metadata["tx_trace_archive_sha256"]:
        raise RuntimeError("TC7201 trace archive link does not match the manifest")

    owned_hashes = _inventory_hashes(inventory) | _verify_trace(trace_manifest, ROOT)
    missing = sorted(
        tensor.content_sha256
        for tensor in manifest.tensors
        if tensor.content_sha256 not in owned_hashes
    )
    if missing:
        raise RuntimeError(
            "TC7201 semantic tensors are absent from aerial_lls-owned fixtures: "
            + ", ".join(missing)
        )
    return manifest.to_dict()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument(
        "--tx-trace-manifest", type=Path, default=DEFAULT_TRACE_MANIFEST
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rendered = (
        json.dumps(
            export_manifest(args.manifest, args.inventory, args.tx_trace_manifest),
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    if args.output is None:
        print(rendered, end="")
    else:
        args.output.write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

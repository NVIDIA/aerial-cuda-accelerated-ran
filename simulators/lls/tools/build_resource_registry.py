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

"""Build aerial_lls's packaged-resource registry from its curated layout."""

from __future__ import annotations

import gzip
import json
from base64 import b64decode
from hashlib import sha256
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parents[1] / "src" / "aerial_lls" / "data"
REGISTRY = ROOT / "resource_registry.json"
SCHEMA = "lls.package-resource-registry.v1"


LAYOUT = {
    "reference_docs": ("group3_mcs_table.md",),
    "manifests/assurance": (
        "level1_acceptance_manifest.json.gz",
        "pusch_level1_coverage.json",
    ),
    "receiver_tables": (
        "prach_logical_roots_139.txt",
        "prach_logical_roots_839.txt",
        "prach_tables.json",
        "pucch_tables.npz",
        "pxsch_tables.json",
        "srs_receiver_tables.json",
        "srs_rkhs_r2024a.b64",
        "table_QAM16_LLR.txt",
        "table_QAM256_LLR.txt",
        "table_QAM4_LLR.txt",
        "table_QAM64_LLR.txt",
        "table_logIdx2u_139.txt",
        "table_logIdx2u_839.txt",
    ),
    "standards/ldpc": (
        "tanner_bg1.json",
        "tanner_bg2.json",
    ),
    "perf_pattern": tuple(
        sorted(path.name for path in (ROOT / "perf_pattern").glob("*.yaml"))
    ),
    "runsim": tuple(
        sorted(path.name for path in (ROOT / "runsim").iterdir() if path.is_file())
    ),
    "phy_abstraction": (
        "awgn_curves.json",
        "beta_tdl_a.json",
        "beta_uma.json",
    ),
}


def _resource_path(category: str, name: str) -> Path:
    return ROOT / name if category == "reference_docs" else ROOT / category / name


def _media_type(name: str) -> str:
    if name.endswith(".md"):
        return "text/markdown"
    if name.endswith(".json.gz.b64"):
        return "application/json+gzip+base64"
    if name.endswith(".json.gz"):
        return "application/json+gzip"
    if name.endswith(".json"):
        return "application/json"
    if name.endswith((".yaml", ".yml")):
        return "application/yaml"
    if name.endswith(".npz"):
        return "application/x-numpy-npz"
    if name.endswith(".b64"):
        return "application/octet-stream+base64"
    return "text/plain"


def _json_document(path: Path) -> Any | None:
    raw = path.read_bytes()
    if path.name.endswith(".json.gz.b64"):
        raw = gzip.decompress(b64decode(raw))
    elif path.name.endswith(".json.gz"):
        raw = gzip.decompress(raw)
    elif not path.name.endswith(".json"):
        return None
    return json.loads(raw)


def _content_schema(category: str, name: str, embedded_schema: object) -> str:
    if category == "reference_docs":
        return "lls.fixed-mcs-reference-table.v1"
    if embedded_schema:
        return str(embedded_schema)
    if category == "perf_pattern":
        return "lls.perf-pattern-authored-source.v1"
    if category == "runsim":
        return "lls.runsim-regression-fixture.v1"
    normalized = name.replace(".", "-").replace("_", "-")
    if name.endswith((".json", ".json.gz", ".json.gz.b64")):
        return f"lls.packaged-json.{normalized}.v1"
    if name.endswith(".npz"):
        return "lls.numpy-table-archive.v1"
    if name.endswith(".b64"):
        return "lls.base64-binary.v1"
    return "lls.numeric-text-table.v1"


def _record(category: str, name: str) -> dict[str, Any]:
    path = _resource_path(category, name)
    document = _json_document(path)
    embedded_schema = document.get("schema") if isinstance(document, dict) else None
    embedded_source = document.get("source") if isinstance(document, dict) else None
    release = None
    if isinstance(document, dict):
        release = document.get("matlab_release", document.get("matlab"))
    source = str(embedded_source or "LLS packaged resource")
    generator = "generator not recorded"
    if category == "perf_pattern":
        source = "authored aerial_lls PERF-pattern declaration"
        generator = "maintained as aerial_lls package data"
    elif category == "runsim":
        source = "authored aerial_lls RUNSIM regression fixture"
        generator = "maintained as aerial_lls package data"
    if name == "level1_acceptance_manifest.json.gz" and isinstance(document, dict):
        reference = document.get("reference", {})
        implementation = (
            reference.get("implementation", "validated reference")
            if isinstance(reference, dict)
            else "validated reference"
        )
        source = f"{implementation} Level-1 runRegression artifact inventory"
        generator = "tools/build_level1_acceptance_manifest.py"
    if release:
        source = f"{source}; MATLAB {release}"
    return {
        "key": name,
        "path": path.relative_to(ROOT).as_posix(),
        "category": category,
        "media_type": _media_type(name),
        "content_schema": _content_schema(category, name, embedded_schema),
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "owner": category.split("/", 1)[0],
        "provenance": {
            "source": source,
            "generator": generator,
        },
    }


def main() -> None:
    declared = {name for names in LAYOUT.values() for name in names}
    duplicates = sum(len(names) for names in LAYOUT.values()) - len(declared)
    if duplicates:
        raise ValueError("resource layout contains duplicate legacy keys")
    expected = {
        _resource_path(category, name).relative_to(ROOT).as_posix()
        for category, names in LAYOUT.items()
        for name in names
    }
    present = {
        path.relative_to(ROOT).as_posix()
        for path in ROOT.rglob("*")
        if path.is_file() and path != REGISTRY
    }
    if present != expected:
        raise ValueError(
            f"resource layout mismatch: missing={sorted(expected - present)}, "
            f"undeclared={sorted(present - expected)}"
        )
    document = {
        "schema": SCHEMA,
        "description": "Installed LLS resource inventory",
        "resources": [
            _record(category, name)
            for category, names in LAYOUT.items()
            for name in names
        ],
    }
    REGISTRY.write_text(
        json.dumps(document, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
